//! SQL abstract syntax tree node definitions produced by `parser.zig` and consumed
//! by the analyzer, planner, and executor.

const std = @import("std");
const Allocator = std.mem.Allocator;
const catalog = @import("catalog.zig");
const Domain = @import("domain.zig").Domain;
const Composite = @import("composite.zig").Composite;
const Enumeration = @import("enumeration.zig").Enumeration;
const extended = @import("extended.zig");
const range_mod = @import("range.zig");
const schema = @import("schema.zig");
const tokenizer = @import("tokenizer.zig");
const TokenType = tokenizer.TokenType;

/// A name that may be qualified with a table/schema prefix.
/// Stored as byte offsets into the original SQL source.
pub const Name = struct {
    /// The identifier text (e.g., "id", "users")
    name: []const u8,
    /// Optional table/schema prefix (e.g., "t1" in "t1.id")
    prefix: ?[]const u8 = null,
    /// Written as `(prefix).name`. The prefix can also be a column that has a row.
    is_field: bool = false,
};

/// SQL data type as declared in DDL.
pub const DataType = enum {
    /// Until Silica 2.0, INTEGER had eight bytes too.
    type_bigint,
    /// INT, until Silica 2.0.
    type_old_int,
    /// Until Silica 2.0, also REAL.
    type_double,
    type_text,
    type_blob,
    type_boolean,
    type_varchar,
    type_date,
    type_time,
    type_timestamp,
    type_timestamptz,
    type_interval,
    type_numeric,
    type_decimal,
    type_uuid,
    type_inet,
    type_cidr,
    /// A text whose letters have no case when it is compared. It is one of `extension.zig`.
    type_citext,
    /// Another one of an extension. The precision is an `extended.Kind`.
    type_extended,
    type_serial,
    type_bigserial,
    type_array,
    type_json,
    type_jsonb,
    type_jsonpath,
    type_tsvector,
    type_tsquery,
    /// One that CREATE TYPE has made, see `TypeModifier.enumeration`.
    type_enum,
    /// The type of a row that CREATE TYPE has made, see `TypeModifier.composite`.
    type_composite,
    type_integer,
    type_smallint,
    type_smallserial,
    type_real,
    type_char,
    /// One whose values number the objects of the catalog, such as `oid` and `regclass`. The
    /// precision is a `catalog.ObjectType`.
    type_object,
    /// The precision is a `range.Kind`.
    type_range,
    type_multirange,
    /// `anyelement` and its like, which only functions have. See `polymorphic.zig`.
    type_polymorphic,
    /// `name` and `"char"`, the types of the names and the codes in the catalog.
    type_name,
    type_code,
    /// A text that is the name of a cursor.
    type_refcursor,

    /// The type that has this number in the functions and the domains of a file of Silica 2.0 and
    /// older. Newer files have the numbers of `catalog.ColumnType`.
    pub fn ofSilica2(number: u8) ?DataType {
        const types = [_]DataType{
            .type_bigint,  .type_old_int,   .type_double,   .type_text,
            .type_blob,    .type_boolean,   .type_varchar,  .type_date,
            .type_time,    .type_timestamp, .type_interval, .type_numeric,
            .type_decimal, .type_uuid,      .type_serial,   .type_bigserial,
            .type_array,   .type_json,      .type_jsonb,    .type_tsvector,
            .type_tsquery,
        };
        return if (number < types.len) types[number] else null;
    }
};

/// What a type has beside its name: `VARCHAR(length)`, `NUMERIC(precision, scale)`, `element[]`.
/// Zero stands for no limit. `TIMESTAMP(3)` is one for the seconds, and has the same as the
/// `NUMERIC(5, 3)` that they are.
pub const TypeModifier = struct {
    element: ?DataType = null,
    length: u32 = 0,
    precision: u16 = 0,
    scale: i16 = 0,
    /// Null in a statement that the parser has read without a catalog.
    enumeration: ?*const Enumeration = null,
    /// The domain that is named. The rest is the type of its values.
    domain: ?*const Domain = null,
    composite: ?*const Composite = null,
};

pub const TypeName = struct {
    data_type: DataType,
    modifier: TypeModifier = .{},
};

/// Which JSON shape `IS JSON` should accept. `.value` accepts any valid JSON
/// document (the bare `IS JSON` form); the others narrow to a specific shape.
pub const JsonTypeCheck = enum {
    value,
    object,
    array,
    scalar,
};

/// A condition that every row has to fulfil, and its text.
pub const Check = struct {
    expr: *const Expr,
    sql: []const u8 = "",
};

/// When a constraint is checked. The bits are in the database file.
pub const ConstraintFlags = packed struct(u8) {
    /// SET CONSTRAINTS can put the check off to the end of the transaction.
    is_deferrable: bool = false,
    /// The check is there without SET CONSTRAINTS.
    is_deferred: bool = false,
    /// NOT VALID: rows that are older than the constraint may break it.
    is_not_valid: bool = false,
    _: u5 = 0,
};

/// What stands behind the type of a column in CREATE TABLE and ALTER TABLE.
pub const ColumnConstraint = struct {
    /// Null if the statement gives none.
    name: ?[]const u8 = null,
    rule: ColumnRule,
    flags: ConstraintFlags = .{},
};

pub const ColumnRule = union(enum) {
    primary_key: struct {
        autoincrement: bool = false,
    },
    not_null,
    unique: KeyIndex,
    default: struct {
        expr: *const Expr,
        sql: []const u8,
    },
    check: Check,
    foreign_key: References,
};

/// What stands after REFERENCES: the rows that a foreign key names.
pub const References = struct {
    table: []const u8,
    /// Empty if the statement does not say it. Then it is the PRIMARY KEY.
    columns: []const []const u8 = &.{},
    /// `MATCH FULL`: either all columns of the key are NULL or none of them.
    is_full: bool = false,
    on_delete: ForeignKeyAction = .no_action,
    on_update: ForeignKeyAction = .no_action,
    /// The columns that `ON DELETE SET NULL (column)` changes. Empty for all of the key.
    cleared_columns: []const []const u8 = &.{},
};

/// What becomes of the rows that name a row when it goes or gets another key. The numbers are in
/// the database file.
pub const ForeignKeyAction = enum(u8) {
    /// An error, if no other row has the key after the statement.
    no_action = 0,
    /// An error.
    restrict = 1,
    /// They go too, or get the new key.
    cascade = 2,
    set_null = 3,
    set_default = 4,
};

/// Columns of a table that name a row of another one, or of the same one.
pub const ForeignKey = struct {
    columns: []const []const u8,
    references: References,
};

/// Column definition in a CREATE TABLE statement.
pub const ColumnDef = struct {
    name: []const u8,
    data_type: ?DataType = null,
    modifier: TypeModifier = .{},
    constraints: []const ColumnConstraint = &.{},
    generated_expr_sql: ?[]const u8 = null,
    identity: ?IdentityColumn = null,
};

/// `GENERATED {ALWAYS | BY DEFAULT} AS IDENTITY (options)`: the column takes its values from a
/// sequence of its own.
pub const IdentityColumn = struct {
    kind: Identity,
    options: SequenceOptions = .{},
};

pub const Identity = enum(u8) {
    /// A statement can give the column another value.
    by_default = 1,
    /// Only with OVERRIDING SYSTEM VALUE.
    always = 2,
};

/// A constraint in CREATE TABLE and ALTER TABLE that does not belong to one column.
pub const TableConstraint = struct {
    /// Null if the statement gives none.
    name: ?[]const u8 = null,
    rule: TableRule,
    flags: ConstraintFlags = .{},
};

pub const TableRule = union(enum) {
    primary_key: Key,
    unique: Key,
    check: Check,
    foreign_key: ForeignKey,
    exclusion: Exclusion,
};

/// The columns whose values may be in one row only.
pub const Key = struct {
    columns: []const []const u8,
    index: KeyIndex = .{},
};

/// What a key says about its index.
pub const KeyIndex = struct {
    /// INCLUDE: columns that are in the index too, and do not belong to the key.
    included_columns: []const []const u8 = &.{},
    /// NULLS NOT DISTINCT: two rows cannot both have a NULL there.
    are_nulls_equal: bool = false,
};

/// EXCLUDE: an index that has no name and no table yet, and the operator of each of its columns.
pub const Exclusion = struct {
    index: CreateIndexStmt,
    signs: []const []const u8,
};

/// ORDER BY direction.
pub const OrderDirection = enum { asc, desc };

/// NULL ordering in ORDER BY.
pub const NullsOrder = enum { first, last };

/// A single ORDER BY item.
pub const OrderByItem = struct {
    expr: *const Expr,
    direction: OrderDirection = .asc,
    nulls: ?NullsOrder = null,
};

/// JOIN type.
pub const JoinType = enum {
    inner,
    left,
    right,
    full,
    cross,
};

/// A single JOIN clause.
pub const JoinClause = struct {
    join_type: JoinType = .inner,
    table: *const TableRef,
    on_condition: ?*const Expr = null,
    /// USING and NATURAL, in the place of ON.
    using: ?Using = null,
};

/// The columns that a JOIN makes one.
pub const Using = struct {
    /// Null for NATURAL: all names that both sides have.
    columns: ?[]const []const u8,
    /// `USING (id) AS shared`
    alias: ?[]const u8 = null,
};

/// TABLESAMPLE sampling method (SQL:2003).
pub const SampleMethod = enum { bernoulli, system };

/// TABLESAMPLE clause: method (percent) [REPEATABLE (seed)].
pub const TableSample = struct {
    method: SampleMethod,
    percent: f64,
    seed: ?i64 = null,
};

/// Table reference in FROM clause.
pub const TableRef = union(enum) {
    /// Simple table name with optional alias
    table_name: struct {
        name: []const u8,
        /// Written with its schema, as `public.users`. That is never a WITH query.
        is_in_schema: bool = false,
        /// Without the rows of its partitions: `FROM ONLY t`.
        is_only: bool = false,
        alias: ?[]const u8 = null,
        tablesample: ?TableSample = null,
    },
    /// Subquery with alias
    subquery: struct {
        select: *const SelectStmt,
        alias: []const u8,
        is_lateral: bool = false,
        /// New names for the first columns, as in `(SELECT ...) AS q (a, b)`.
        column_names: []const []const u8 = &.{},
        /// Whether there has to be a name for each column: `SET (a, b) = (SELECT ...)`.
        names_all: bool = false,
        /// Whether it is nothing but a table with other names: `FROM t AS q (a, b)`.
        is_table: bool = false,
    },
    /// Table function call: func(args...) with optional alias. As in PostgreSQL, the arguments can
    /// read the tables before it, with and without the word LATERAL.
    table_function: struct {
        name: []const u8,
        args: []const *const Expr,
        alias: ?[]const u8 = null,
        /// WITH ORDINALITY appends a 1-based integer column named "ordinality".
        with_ordinality: bool = false,
        /// Column name aliases from AS t(col1, col2) syntax. When non-empty, overrides default
        /// names.
        column_names: []const []const u8 = &.{},
        /// The columns of the rows of a function that a user has made. Empty for the others.
        columns: []const FunctionParam = &.{},
        overload: Overload = .only,
    },
    /// VALUES table expression in FROM clause:
    /// (VALUES (r1c1, r1c2), (r2c1, r2c2)) AS alias(col1, col2)
    values_table: struct {
        rows: []const []const *const Expr,
        alias: []const u8,
        column_names: []const []const u8 = &.{},
        is_lateral: bool = false,
    },
    /// Tables that are joined before the rest of FROM: `(a JOIN b ON ...)`, or `a JOIN b ON ...`
    /// between commas.
    joined: JoinedTables,
};

/// `first JOIN ... JOIN ...`
pub const JoinedTables = struct {
    first: *const TableRef,
    joins: []const JoinClause = &.{},
};

/// SELECT result column.
pub const ResultColumn = union(enum) {
    /// All columns: *
    all_columns,
    /// All columns from a table: t.*
    table_all_columns: []const u8,
    /// Expression with optional alias: expr AS alias
    expr: struct {
        value: *const Expr,
        alias: ?[]const u8 = null,
    },
};

/// Whether the column is `(expression).*`, the fields of a row.
pub fn isRowStar(column: ResultColumn) bool {
    if (column != .expr or column.expr.value.* != .field) return false;
    return std.mem.eql(u8, column.expr.value.field.name, "*");
}

/// The name of a result column that has no alias.
pub fn outputName(expr: *const Expr) []const u8 {
    return ownName(expr) orelse switch (expr.*) {
        .cast => |conversion| typeName(conversion),
        .case_expr => "case",
        .paren => |inner| outputName(inner),
        .array_subscript => |subscript| outputName(subscript.array),
        .subquery => |query| switch (query.columns[0]) {
            .expr => |column| outputName(column.value),
            else => no_name,
        },
        else => no_name,
    };
}

const no_name = "?column?";

/// The name that also a CAST around the expression has, as in PostgreSQL.
fn ownName(expr: *const Expr) ?[]const u8 {
    return switch (expr.*) {
        .column_ref => |name| name.name,
        .field => |field| field.name,
        .function_call => |call| if (call.is_operator)
            null
        else
            call.written orelse schema.ownName(call.name),
        .window_function => |call| call.written orelse call.name,
        .ordered_set_agg => |call| call.name,
        .cast => |conversion| conversion.function orelse ownName(conversion.expr),
        .array_subscript => |subscript| ownName(subscript.array),
        .paren => |inner| ownName(inner),
        .case_expr => |case| if (case.else_expr) |value| ownName(value) else null,
        .array_constructor, .array_subquery => "array",
        .row_constructor, .record => "row",
        .exists => |exists| if (exists.negated) null else "exists",
        .subquery => |query| switch (query.columns[0]) {
            .expr => |column| column.alias orelse ownName(column.value),
            else => null,
        },
        else => null,
    };
}

/// The name of PostgreSQL for the type of a CAST.
fn typeName(conversion: @FieldType(Expr, "cast")) []const u8 {
    if (conversion.modifier.domain) |domain| return schema.ownName(domain.name);
    var element = conversion.target_type;
    if (element == .type_array) element = conversion.modifier.element orelse .type_text;
    return switch (element) {
        .type_bigint, .type_old_int, .type_bigserial => "int8",
        .type_integer, .type_serial => "int4",
        .type_smallint, .type_smallserial => "int2",
        .type_double => "float8",
        .type_real => "float4",
        .type_name => "name",
        .type_code => "char",
        .type_refcursor => "refcursor",
        .type_object => object: {
            const object = catalog.ObjectType.of(.integer, .fromAst(null, conversion.modifier)).?;
            break :object @tagName(object);
        },
        .type_range, .type_multirange => |own| range: {
            const kind = range_mod.Kind.of(conversion.modifier.precision).?;
            break :range if (own == .type_range) kind.name() else kind.multirangeName();
        },
        .type_blob => "bytea",
        .type_boolean => "bool",
        .type_decimal => "numeric",
        .type_varchar => "varchar",
        .type_char => "bpchar",
        .type_enum => if (conversion.modifier.enumeration) |found|
            schema.ownName(found.name)
        else
            "enum",
        .type_composite => if (conversion.modifier.composite) |found|
            schema.ownName(found.name)
        else
            "record",
        .type_extended => if (extended.Kind.of(conversion.modifier.precision)) |kind|
            kind.name()
        else
            "extended",
        else => |other| @tagName(other)["type_".len..],
    };
}

/// Window function call payload: func(...) OVER (PARTITION BY ... ORDER BY ... frame)
pub const WindowFunctionExpr = struct {
    /// Function name (e.g., "row_number", "rank", "sum")
    name: []const u8,
    /// The name in the statement, if it is not `name` that does what it says.
    written: ?[]const u8 = null,
    /// As in a call without OVER.
    is_open_json: bool = false,
    is_own_aggregate: bool = false,
    overload: Overload = .only,
    /// Function arguments (empty for ROW_NUMBER, RANK, etc.)
    args: []const *const Expr = &.{},
    /// DISTINCT in function args (e.g., COUNT(DISTINCT x) OVER ...)
    distinct: bool = false,
    /// FILTER (WHERE ...) before OVER
    filter_clause: ?*const Expr = null,
    /// PARTITION BY expressions
    partition_by: []const *const Expr = &.{},
    /// ORDER BY within the window
    order_by: []const OrderByItem = &.{},
    /// Optional frame specification
    frame: ?*const WindowFrameSpec = null,
    /// Named window reference (e.g., OVER w) — resolved by planner
    window_name: ?[]const u8 = null,
    /// The window that it begins with, as in `OVER (w ROWS 1 PRECEDING)`.
    base: ?[]const u8 = null,
};

/// SQL expression node (recursive).
pub const Expr = union(enum) {
    /// Integer literal
    integer_literal: i64,
    /// Float literal
    float_literal: f64,
    /// A number with more digits than an i64 or an f64 keeps, as it is written.
    numeric_literal: []const u8,
    /// String literal (without quotes)
    string_literal: []const u8,
    /// Blob literal
    blob_literal: []const u8,
    /// A value of `extended.zig`. The parser makes one only of `B'01'`. A text of the statement
    /// becomes one as soon as its type is known, so that no row has to read it again.
    extended_literal: []const u8,
    /// Boolean literal
    boolean_literal: bool,
    /// NULL literal
    null_literal,
    /// DEFAULT in the place of a value for INSERT or UPDATE. The parser allows it nowhere else.
    column_default,
    /// Column reference (optionally qualified)
    column_ref: Name,
    /// Unary operation: NOT expr, -expr
    unary_op: struct {
        op: UnaryOp,
        operand: *const Expr,
        size: IntegerSize = .eight,
    },
    /// Binary operation: expr op expr
    binary_op: struct {
        op: BinaryOp,
        left: *const Expr,
        right: *const Expr,
        size: IntegerSize = .eight,
    },
    /// Function call: func(args...)
    function_call: struct {
        name: []const u8,
        args: []const *const Expr,
        distinct: bool = false,
        filter_clause: ?*const Expr = null,
        /// ORDER BY inside an aggregate: string_agg(col, ',' ORDER BY col)
        order_by: []const OrderByItem = &.{},
        /// The statement has an operator here, such as `array || element`.
        is_operator: bool = false,
        /// A function of the user that gives any number of rows.
        is_set: bool = false,
        /// A function that CREATE AGGREGATE has made.
        is_own_aggregate: bool = false,
        /// The name in the statement, if it is not `name` that does what it says.
        written: ?[]const u8 = null,
        /// The function gives a JSONB if one of its arguments is one. See `json_constructor.zig`.
        is_open_json: bool = false,
        /// The type of the row that a function of `json_fields.zig` makes.
        row_type: ?*const Composite = null,
        /// The function of an extension that `typing.zig` has found, so that not each row has to.
        of_extension: ?*const ExtensionFunction = null,
        overload: Overload = .only,
        size: IntegerSize = .eight,
    },
    /// expr BETWEEN low AND high
    between: struct {
        expr: *const Expr,
        low: *const Expr,
        high: *const Expr,
        negated: bool = false,
    },
    /// expr IN (values...) or expr IN (subquery)
    in_list: struct {
        expr: *const Expr,
        list: []const *const Expr,
        negated: bool = false,
    },
    /// expr IS NULL / expr IS NOT NULL
    is_null: struct {
        expr: *const Expr,
        negated: bool = false,
    },
    /// expr IS [NOT] DISTINCT FROM expr
    is_distinct_from: struct {
        left: *const Expr,
        right: *const Expr,
        /// true = IS NOT DISTINCT FROM, false = IS DISTINCT FROM
        negated: bool = false,
        /// Whether it is written `expr IS [NOT] TRUE`, or FALSE. Then `right` is that value.
        is_truth: bool = false,

        /// As the statement has it, for a message.
        pub fn truth(self: @This()) []const u8 {
            if (self.right.boolean_literal) {
                return if (self.negated) "IS TRUE" else "IS NOT TRUE";
            }
            return if (self.negated) "IS FALSE" else "IS NOT FALSE";
        }
    },
    /// expr IS [NOT] JSON [VALUE|OBJECT|ARRAY|SCALAR]  (SQL:2016)
    is_json: struct {
        expr: *const Expr,
        negated: bool = false,
        json_type: JsonTypeCheck = .value,
        has_unique_keys: bool = false,
    },
    /// expr LIKE pattern
    like: struct {
        expr: *const Expr,
        pattern: *const Expr,
        negated: bool = false,
        ilike: bool = false,
        similar: bool = false,

        /// The name of its operator.
        pub fn sign(self: @This()) []const u8 {
            if (self.ilike) return if (self.negated) "!~~*" else "~~*";
            return if (self.negated) "!~~" else "~~";
        }
    },
    /// CASE [expr] WHEN ... THEN ... [ELSE ...] END
    case_expr: struct {
        operand: ?*const Expr = null,
        when_clauses: []const WhenClause,
        else_expr: ?*const Expr = null,
    },
    /// CAST(expr AS type)
    cast: struct {
        expr: *const Expr,
        target_type: DataType,
        modifier: TypeModifier = .{},
        /// The name of the type if it is written as a function: `date(at)`.
        function: ?[]const u8 = null,
    },
    /// Parenthesized expression
    paren: *const Expr,
    /// Subquery expression (scalar subquery)
    subquery: *const SelectStmt,
    /// ARRAY(subquery) — the values of its only column
    array_subquery: *const SelectStmt,
    /// EXISTS (subquery) — returns true if subquery has any rows
    exists: struct {
        subquery: *const SelectStmt,
        negated: bool = false,
    },
    /// Window function call: func(...) OVER (PARTITION BY ... ORDER BY ... frame)
    window_function: WindowFunctionExpr,
    /// Ordered-set aggregate: func(args) WITHIN GROUP (ORDER BY ...)
    ordered_set_agg: struct {
        name: []const u8,
        args: []const *const Expr,
        order_by: []const OrderByItem,
        filter_clause: ?*const Expr = null,
    },
    /// ARRAY[expr, expr, ...] constructor
    array_constructor: []const *const Expr,
    /// `a[1]`, `m[1][2]` or `a[2:3]`. The first element has the number 1.
    array_subscript: struct {
        array: *const Expr,
        places: []const ArrayPlace,
    },
    /// The value with a new one in a part of it, for `SET a[2] = 5` and `SET home.city = 'x'`.
    part_change: struct {
        whole: *const Expr,
        steps: []const PartStep,
        value: *const Expr,
    },
    /// expr op ANY(array) — true if comparison holds for any array element
    any: struct {
        expr: *const Expr,
        op: BinaryOp,
        array: *const Expr,
    },
    /// expr op ALL(array) — true if comparison holds for all array elements
    all: struct {
        expr: *const Expr,
        op: BinaryOp,
        array: *const Expr,
    },
    /// ROW(expr, expr, ...) or (expr, expr, ...) — row value constructor (SQL:2003)
    row_constructor: []const *const Expr,
    /// `(row).name`, for a row that is no table.
    field: struct { row: *const Expr, name: []const u8 },

    /// A row whose fields have names. `names` is as in record.zig.
    record: struct { names: []const u8, values: []const *const Expr },
    /// Bind parameter: ?
    bind_parameter: u32,
};

pub const WhenClause = struct {
    condition: *const Expr,
    result: *const Expr,
};

/// The bytes of a whole number that an operator or a function gives. One without room in them is
/// an error.
pub const IntegerSize = enum(u8) { eight = 8, four = 4, two = 2 };

pub const UnaryOp = enum {
    negate,
    not,
    bitwise_not,
};

pub const BinaryOp = enum {
    // Arithmetic
    add,
    subtract,
    multiply,
    divide,
    modulo,

    // Comparison
    equal,
    not_equal,
    less_than,
    greater_than,
    less_than_or_equal,
    greater_than_or_equal,

    // Logical
    @"and",
    @"or",

    // String
    concat,

    // Bitwise
    bitwise_and,
    bitwise_or,
    bitwise_xor,
    left_shift,
    right_shift,

    // JSON operators
    json_extract, // ->
    json_extract_text, // ->>
    json_contains, // @>
    json_contained_by, // <@
    json_key_exists, // ?
    json_any_key_exists, // ?|
    json_all_keys_exist, // ?&
    json_path_extract, // #>
    json_path_extract_text, // #>>
    json_delete_path, // #-

    // Full-text search
    /// `@@`, for a search in text and for a path into JSON.
    ts_match,

    /// Whether it gives a BOOLEAN.
    pub fn isCondition(self: BinaryOp) bool {
        return switch (self) {
            .equal, .not_equal, .less_than, .greater_than => true,
            .less_than_or_equal, .greater_than_or_equal, .@"and", .@"or" => true,
            .json_contains, .json_contained_by, .ts_match => true,
            .json_key_exists, .json_any_key_exists, .json_all_keys_exist => true,
            .add, .subtract, .multiply, .divide, .modulo, .concat => false,
            .bitwise_and, .bitwise_or, .bitwise_xor, .left_shift, .right_shift => false,
            .json_extract, .json_extract_text, .json_path_extract => false,
            .json_path_extract_text, .json_delete_path => false,
        };
    }

    /// How a statement writes it.
    pub fn sign(self: BinaryOp) []const u8 {
        return switch (self) {
            .add => "+",
            .subtract => "-",
            .multiply => "*",
            .divide => "/",
            .modulo => "%",
            .equal => "=",
            .not_equal => "<>",
            .less_than => "<",
            .greater_than => ">",
            .less_than_or_equal => "<=",
            .greater_than_or_equal => ">=",
            .@"and" => "AND",
            .@"or" => "OR",
            .concat => "||",
            .bitwise_and => "&",
            .bitwise_or => "|",
            .bitwise_xor => "#",
            .left_shift => "<<",
            .right_shift => ">>",
            .json_extract => "->",
            .json_extract_text => "->>",
            .json_contains => "@>",
            .json_contained_by => "<@",
            .json_key_exists => "?",
            .json_any_key_exists => "?|",
            .json_all_keys_exist => "?&",
            .json_path_extract => "#>",
            .json_path_extract_text => "#>>",
            .json_delete_path => "#-",
            .ts_match => "@@",
        };
    }
};

/// Window frame mode: ROWS, RANGE, or GROUPS.
pub const WindowFrameMode = enum {
    rows,
    range,
    groups,
};

/// Window frame bound specification.
pub const WindowFrameBound = union(enum) {
    /// UNBOUNDED PRECEDING
    unbounded_preceding,
    /// UNBOUNDED FOLLOWING
    unbounded_following,
    /// CURRENT ROW
    current_row,
    /// <expr> PRECEDING
    expr_preceding: *const Expr,
    /// <expr> FOLLOWING
    expr_following: *const Expr,

    /// How far it is from the row, if it says that.
    pub fn offset(self: WindowFrameBound) ?*const Expr {
        return switch (self) {
            .expr_preceding, .expr_following => |expr| expr,
            else => null,
        };
    }
};

/// Window frame exclusion (SQL:2011 EXCLUDE clause).
pub const FrameExclusion = enum {
    /// EXCLUDE NO OTHERS (default) — exclude nothing.
    no_others,
    /// EXCLUDE CURRENT ROW — exclude the current row from the frame.
    current_row,
    /// EXCLUDE GROUP — exclude all peers (rows with the same ORDER BY key).
    group,
    /// EXCLUDE TIES — exclude peers but not the current row itself.
    ties,
};

/// Window frame specification: ROWS/RANGE/GROUPS BETWEEN ... AND ... [EXCLUDE ...]
pub const WindowFrameSpec = struct {
    mode: WindowFrameMode = .range,
    start: WindowFrameBound = .unbounded_preceding,
    end: WindowFrameBound = .current_row,
    exclusion: FrameExclusion = .no_others,
};

/// Named window definition in WINDOW clause.
pub const WindowDef = struct {
    name: []const u8,
    /// The window that it begins with, as in `WINDOW v AS (w ORDER BY id)`.
    base: ?[]const u8 = null,
    partition_by: []const *const Expr = &.{},
    order_by: []const OrderByItem = &.{},
    frame: ?*const WindowFrameSpec = null,
};

/// CYCLE of a WITH query that reads itself: it ends the way of a row that comes again.
pub const CycleClause = struct {
    /// Columns to track for cycle detection (e.g., "id")
    columns: []const []const u8,
    /// Column name added to CTE output that marks cycle rows
    cycle_column: []const u8,
    /// Value assigned to cycle_column when a cycle is detected
    cycle_value: *const Expr,
    /// Value assigned to cycle_column when no cycle (default)
    no_cycle_value: *const Expr,
    /// The column of USING, with the rows on the way.
    path_column: ?[]const u8 = null,
};

/// SEARCH of a WITH query that reads itself: a column with the order of the rows.
pub const SearchClause = struct {
    columns: []const []const u8,
    /// First all rows of a depth, and not first the rows that come from a row.
    is_breadth_first: bool,
    /// The name of the new column.
    column: []const u8,
};

/// What a WITH query shows of the way to each of its rows.
pub const Trail = struct {
    search: ?SearchClause = null,
    cycle: ?CycleClause = null,

    pub const Column = struct {
        name: []const u8,
        kind: enum {
            /// The rows on the way, from the first one on.
            rows,
            /// The depth and the columns of the row itself.
            depth,
            /// Whether the row has come again.
            mark,
        },
    };

    pub fn isEmpty(trail: *const Trail) bool {
        return trail.search == null and trail.cycle == null;
    }

    /// The columns behind those of the query.
    pub fn columns(trail: *const Trail, buffer: *[3]Column) []const Column {
        var list: std.ArrayList(Column) = .initBuffer(buffer);
        if (trail.search) |search| list.appendAssumeCapacity(.{
            .name = search.column,
            .kind = if (search.is_breadth_first) .depth else .rows,
        });
        const cycle = trail.cycle orelse return list.items;
        list.appendAssumeCapacity(.{ .name = cycle.cycle_column, .kind = .mark });
        if (cycle.path_column) |name| list.appendAssumeCapacity(.{ .name = name, .kind = .rows });
        return list.items;
    }
};

/// The queries before a statement that it can read like tables.
pub const With = struct {
    queries: []const CteDefinition = &.{},
    is_recursive: bool = false,

    pub fn hasChanges(self: *const With) bool {
        for (self.queries) |*query| if (query.body == .change) return true;
        return false;
    }
};

/// One query of WITH.
pub const CteDefinition = struct {
    /// CTE name (used as table reference in main query)
    name: []const u8,
    body: Body,
    /// Optional explicit column names for the CTE
    column_names: []const []const u8 = &.{},
    /// What SEARCH and CYCLE behind a query that reads itself say.
    trail: Trail = .{},
    /// What AS [NOT] MATERIALIZED says, or null without it.
    is_materialized: ?bool = null,

    pub const Body = union(enum) {
        select: *const SelectStmt,
        /// An INSERT, an UPDATE, a DELETE or a MERGE. The rows are those of its RETURNING. Only the
        /// WITH of a whole statement can have one.
        change: *const Stmt,
    };
};

/// Set operation type for UNION, INTERSECT, EXCEPT.
pub const SetOpType = enum {
    @"union",
    union_all,
    intersect,
    /// Keeps as many of the same row as the side with fewer of them has.
    intersect_all,
    except,
    /// Takes away one row for each of the right side.
    except_all,

    pub fn isIntersect(self: SetOpType) bool {
        return self == .intersect or self == .intersect_all;
    }

    pub fn isUnion(self: SetOpType) bool {
        return self == .@"union" or self == .union_all;
    }
};

/// A chained set operation: current SELECT <op> next SELECT.
pub const SetOperation = struct {
    op: SetOpType,
    right: *const SelectStmt,
    /// What the values of each column become, if one side has another type than the other. The
    /// parser does not know the types: `typing.shareTypes` fills them in. Null is as they are.
    types: []const ?TypeName = &.{},
};

/// SELECT statement.
pub const SelectStmt = struct {
    with: With = .{},
    distinct: bool = false,
    /// DISTINCT ON expressions — when non-empty, dedup is based on these expressions only.
    /// The first row per unique combination of these expressions is returned.
    distinct_on: []const *const Expr = &.{},
    columns: []const ResultColumn = &.{},
    from: ?*const TableRef = null,
    joins: []const JoinClause = &.{},
    where: ?*const Expr = null,
    group_by: []const *const Expr = &.{},
    /// GROUP BY specification (ROLLUP/CUBE/GROUPING SETS)
    /// If non-null, overrides group_by with expanded grouping spec
    /// All sets of keys if GROUP BY has more than keys: those of GROUPING SETS, ROLLUP and CUBE.
    /// `group_by` is empty then.
    grouping_sets: ?[]const []const *const Expr = null,
    having: ?*const Expr = null,
    order_by: []const OrderByItem = &.{},
    limit: ?*const Expr = null,
    offset: ?*const Expr = null,
    with_ties: bool = false,
    /// Named window definitions (WINDOW w AS (...), ...)
    window_defs: []const WindowDef = &.{},
    /// Optional set operation chaining (UNION, INTERSECT, EXCEPT)
    set_operation: ?*const SetOperation = null,
    /// Row-level locking clauses (FOR UPDATE / FOR SHARE ...)
    locking_clauses: []const LockingClause = &.{},
};

/// Strength of a row-level locking clause.
pub const LockStrength = enum {
    update, // FOR UPDATE — exclusive lock
    no_key_update, // FOR NO KEY UPDATE — exclusive lock (weaker, not used in key)
    share, // FOR SHARE — shared lock
    key_share, // FOR KEY SHARE — shared lock (weaker)
};

/// Wait policy when a row lock cannot be immediately acquired.
pub const LockWaitPolicy = enum {
    wait, // Default: block until lock acquired
    nowait, // Return error if lock cannot be acquired immediately
    skip_locked, // Skip rows that are currently locked
};

/// A single FOR UPDATE/SHARE locking clause.
pub const LockingClause = struct {
    strength: LockStrength,
    /// Optional table list: FOR UPDATE OF t1, t2 — empty means all tables
    tables: []const []const u8 = &.{},
    wait_policy: LockWaitPolicy = .wait,
};

pub const OnConflictAction = enum { nothing, update };

/// The columns of a unique index, and the rows that it has to have at least.
pub const ConflictIndex = struct { items: []const IndexItem, condition: ?*const Expr = null };

/// The unique index whose values cannot be there twice.
pub const ConflictTarget = union(enum) {
    /// ON CONFLICT (a, lower(b)) WHERE c
    index: ConflictIndex,
    /// ON CONFLICT ON CONSTRAINT name
    constraint: []const u8,
};

pub const OnConflictClause = struct {
    /// Null stands for all of them.
    conflict_target: ?ConflictTarget = null,
    action: OnConflictAction,
    /// SET assignments for DO UPDATE action (empty for DO NOTHING)
    assignments: []const Assignment = &.{},
    /// Which of the rows that are there DO UPDATE changes. Null for all.
    where: ?*const Expr = null,
};

/// MERGE match condition type
pub const MergeMatchCondition = enum {
    matched, // WHEN MATCHED
    not_matched, // WHEN NOT MATCHED [BY TARGET]
    not_matched_source, // WHEN NOT MATCHED BY SOURCE
};

/// MERGE action type
pub const MergeAction = union(enum) {
    update: struct {
        assignments: []const Assignment,
    },
    delete,
    insert: MergeInsert,
    /// DO NOTHING
    nothing,
};

pub const MergeInsert = struct {
    columns: ?[]const []const u8 = null,
    overriding: Overriding = .nothing,
    values: []const *const Expr,
};

/// MERGE WHEN clause
pub const MergeWhenClause = struct {
    condition: MergeMatchCondition,
    extra_cond: ?*const Expr = null,
    action: MergeAction,
};

/// MERGE statement
pub const MergeStmt = struct {
    with: With = .{},
    target: []const u8,
    /// As in `UpdateStmt`.
    is_only: bool = false,
    target_alias: ?[]const u8 = null,
    source: *const TableRef,
    on: *const Expr,
    when_clauses: []const MergeWhenClause,
    returning: ?[]const ResultColumn = null,
};

/// Whose values the identity columns get, if a statement has some for them.
pub const Overriding = enum {
    nothing,
    /// OVERRIDING SYSTEM VALUE: those of the statement, also for GENERATED ALWAYS.
    system_value,
    /// OVERRIDING USER VALUE: those of the sequence.
    user_value,
};

/// INSERT statement.
pub const InsertStmt = struct {
    /// The statement can read these, also in `query` and in RETURNING.
    with: With = .{},
    table: []const u8,
    /// What ON CONFLICT and RETURNING call the table. Null for its name.
    alias: ?[]const u8 = null,
    columns: ?[]const []const u8 = null,
    overriding: Overriding = .nothing,
    values: []const []const *const Expr = &.{},
    /// Gives the rows in the place of `values`.
    query: ?*const SelectStmt = null,
    on_conflict: ?*const OnConflictClause = null,
    returning: ?[]const ResultColumn = null,
};

/// UPDATE statement.
pub const UpdateStmt = struct {
    with: With = .{},
    table: []const u8,
    /// Without the rows of its partitions: `UPDATE ONLY t`.
    is_only: bool = false,
    /// What the statement calls the table. Null for its name.
    alias: ?[]const u8 = null,
    assignments: []const Assignment = &.{},
    /// Other tables, as in `UPDATE t SET ... FROM a, b`. A row that has several partners in them
    /// changes once.
    from: ?JoinedTables = null,
    where: ?*const Expr = null,
    returning: ?[]const ResultColumn = null,
};

/// One dimension of a part of an array: the `2` in `a[2]`, or the `2:3` in `a[2:3]`.
pub const ArrayPlace = struct {
    /// Where a slice begins. Null if nothing is written there, and for an element.
    first: ?*const Expr = null,
    /// The number of the element, or of the last one in a slice. Null if nothing is written there.
    last: ?*const Expr,
    is_slice: bool = false,
};

/// What leads from a value to a part of it.
pub const PartStep = union(enum) {
    field: struct {
        name: []const u8,
        /// The names of all fields as a `Record` has them, from `typing.zig`.
        names: []const u8 = "",
    },
    elements: []const ArrayPlace,
    /// The steps in a JSONB, which `typing.zig` tells from the places in an array.
    keys: []const ArrayPlace,
    /// The key in an `hstore`, which it tells from them too.
    key: []const ArrayPlace,
};

pub const Assignment = struct {
    column: []const u8,
    value: *const Expr,
};

/// DELETE statement.
pub const DeleteStmt = struct {
    with: With = .{},
    table: []const u8,
    /// As in `UpdateStmt`.
    is_only: bool = false,
    alias: ?[]const u8 = null,
    using: ?JoinedTables = null,
    where: ?*const Expr = null,
    returning: ?[]const ResultColumn = null,
};

/// CREATE TABLE statement.
pub const CreateTableStmt = struct {
    if_not_exists: bool = false,
    name: []const u8,
    columns: []const ColumnDef = &.{},
    table_constraints: []const TableConstraint = &.{},
    without_rowid: bool = false,
    strict: bool = false,
    likes: []const LikeClause = &.{},
    /// The query of CREATE TABLE AS. Its columns can get other names, and `WITH NO DATA` does not
    /// run it.
    as_select: ?*const SelectStmt = null,
    /// The query is one that has a name. Then `as_select` gets it when the statement runs.
    as_execute: ?ExecuteStmt = null,
    column_names: []const []const u8 = &.{},
    has_data: bool = true,
    /// The text of the query of CREATE MATERIALIZED VIEW. Empty for a table.
    view_text: []const u8 = "",
    /// Null without ON COMMIT.
    on_commit: ?OnCommit = null,
    /// Null for a table that has its rows itself.
    partition_by: ?PartitionBy = null,
    /// Then `columns` are only the options of columns that the parent has.
    partition_of: ?PartitionOf = null,
};

/// How a table is divided.
pub const PartitionStrategy = enum(u8) { range = 'r', list = 'l', hash = 'h' };

/// PARTITION BY RANGE (day, lower(name)).
pub const PartitionBy = struct {
    strategy: PartitionStrategy,
    /// The columns and expressions of the key.
    items: []const IndexItem,
};

/// PARTITION OF parent FOR VALUES ...
pub const PartitionOf = struct { parent: []const u8, bound: PartitionBound };

/// ATTACH PARTITION
pub const AttachedPartition = struct { name: []const u8, bound: PartitionBound };

/// DETACH PARTITION
pub const DetachedPartition = struct {
    name: []const u8,
    mode: enum { at_once, concurrently, finalize } = .at_once,
};

/// Which rows a partition takes.
pub const PartitionBound = union(enum) {
    /// Those that no other partition takes.
    default,
    /// FOR VALUES IN (...).
    list: []const *const Expr,
    /// FOR VALUES FROM (...) TO (...).
    range: struct { from: []const Edge, to: []const Edge },
    /// FOR VALUES WITH (MODULUS 4, REMAINDER 0).
    hash: struct { modulus: i64, remainder: i64 },

    pub const Edge = union(enum) { min, max, value: *const Expr };
};

/// PREPARE name (types) AS statement.
pub const PrepareStmt = struct {
    name: []const u8,
    /// The types of the first parameters. Null for one that the statement decides.
    types: []const ?TypeName = &.{},
    stmt: *const Stmt,
    /// The text behind AS.
    query: []const u8,
};

/// EXECUTE name (arguments).
pub const ExecuteStmt = struct {
    name: []const u8,
    arguments: []const *const Expr = &.{},
};

/// DECLARE name CURSOR FOR query.
pub const DeclareStmt = struct {
    name: []const u8,
    query: *const SelectStmt,
    /// Where the query begins in the text of the statement.
    query_start: u32 = 0,
    /// Null if the statement says nothing about it.
    is_scroll: ?bool = null,
    is_held: bool = false,
    is_binary: bool = false,
    is_insensitive: bool = false,
};

/// FETCH or MOVE.
pub const FetchStmt = struct {
    name: []const u8,
    /// Whether nobody wants the rows.
    is_move: bool,
    step: CursorStep,
};

/// Where a cursor goes.
pub const CursorStep = union(enum) {
    /// By so many rows, all of which are wanted. A negative number goes back, and 0 stays.
    by: i64,
    /// The same, for the last one of them.
    past: i64,
    /// To the row with this number, from the end if it is negative.
    to: i64,
    to_end,
    to_start,
};

/// What a session tells others, and what it wants to be told.
pub const ChannelStmt = union(enum) {
    listen: []const u8,
    /// Null for all channels.
    unlisten: ?[]const u8,
    notify: struct { name: []const u8, payload: []const u8 },
};

/// DEALLOCATE name.
pub const DeallocateStmt = struct {
    /// Null for ALL.
    name: ?[]const u8,
};

/// What the end of a transaction does with a temporary table.
pub const OnCommit = enum { preserve_rows, delete_rows, drop };

/// `LIKE table INCLUDING ...` among the columns of CREATE TABLE.
pub const LikeClause = struct {
    table: []const u8,
    /// How many of the columns in the statement stand before it.
    place: usize,
    including: Including = .{},

    pub const Including = struct {
        comments: bool = false,
        constraints: bool = false,
        defaults: bool = false,
        generated: bool = false,
        identity: bool = false,
        indexes: bool = false,
    };
};

/// DROP TABLE, DROP VIEW and DROP INDEX.
pub const DropStmt = struct {
    names: []const []const u8,
    if_exists: bool = false,
    /// What needs them goes too.
    cascade: bool = false,
};

/// TRUNCATE TABLE statement.
pub const TruncateStmt = struct {
    names: []const []const u8,
    /// Those behind ONLY. That is an error for a partitioned table, which has no rows itself.
    only_names: []const []const u8 = &.{},
    /// The sequences of the columns begin again.
    restarts_identity: bool = false,
    /// The tables with foreign keys to them are emptied too.
    cascade: bool = false,
};

/// CREATE INDEX statement.
/// One of the columns of an index.
pub const IndexItem = struct {
    expr: *const Expr,
    /// The text of `expr`, for the catalog.
    sql: []const u8,
    direction: OrderDirection = .asc,
    nulls: ?NullsOrder = null,
    /// The name of its operator class, or null for the usual one.
    class: ?[]const u8 = null,

    pub fn ofColumn(arena: *AstArena, name: []const u8) std.mem.Allocator.Error!IndexItem {
        const expr = try arena.create(Expr, .{ .column_ref = .{ .name = name } });
        return .{ .expr = expr, .sql = name };
    }

    /// Whether nothing but a call of a function is in the parentheses. It needs none then.
    pub fn isCall(expr: *const Expr) bool {
        return expr.* == .function_call and !expr.function_call.is_operator;
    }

    /// The column that it is, or null for an expression.
    pub fn column(self: *const IndexItem) ?[]const u8 {
        var inner = self.expr;
        while (inner.* == .paren) inner = inner.paren;
        const is_column = inner.* == .column_ref and !inner.column_ref.is_field;
        return if (is_column) inner.column_ref.name else null;
    }
};

/// The name that PostgreSQL gives to the column of an index with this expression.
pub fn indexedName(expr: *const Expr) []const u8 {
    const name = outputName(expr);
    return if (std.mem.eql(u8, name, no_name)) "expr" else name;
}

pub const CreateIndexStmt = struct {
    if_not_exists: bool = false,
    unique: bool = false,
    /// Build index without blocking concurrent writes to the table
    concurrently: bool = false,
    /// Empty if the statement has none.
    name: []const u8,
    table: []const u8,
    /// The partitions of the table get no index: `ON ONLY t`.
    is_only: bool = false,
    columns: []const IndexItem = &.{},
    /// Non-indexed columns included in the index for covering (index-only) scans
    included_columns: []const []const u8 = &.{},
    /// NULLS NOT DISTINCT: a unique index takes NULL as a value like any other.
    are_nulls_equal: bool = false,
    /// WHERE: only the rows that meet it are in the index.
    condition: ?Check = null,
    /// Index type: "btree" or "hash" (null means default to btree)
    index_type: ?[]const u8 = null,
    /// What WITH says of an HNSW index.
    graph: GraphOptions = .{},
};

pub const GraphOptions = @import("../storage/nearest_graph.zig").Options;

/// Transaction control statement.
pub const TransactionStmt = union(enum) {
    begin: struct {
        mode: TransactionMode = .deferred,
        characteristics: TransactionCharacteristics = .{},
    },
    /// SET TRANSACTION, for the open one.
    set: TransactionCharacteristics,
    /// SET SESSION CHARACTERISTICS, for the ones from now on.
    set_session: TransactionCharacteristics,
    set_constraints: SetConstraints,
    commit: struct {
        /// AND CHAIN: a transaction like this one begins at once.
        is_chained: bool = false,
    },
    rollback: struct {
        savepoint: ?[]const u8 = null,
        is_chained: bool = false,
    },
    savepoint: []const u8,
    release: []const u8,
};

/// SET CONSTRAINTS
pub const SetConstraints = struct {
    /// Null for ALL.
    names: ?[]const []const u8,
    is_deferred: bool,
};

/// Null for what the statement does not say.
pub const TransactionCharacteristics = struct {
    isolation_level: ?IsolationLevel = null,
    is_read_only: ?bool = null,
    is_deferrable: ?bool = null,
};

pub const TransactionMode = enum {
    deferred,
    immediate,
    exclusive,
};

pub const IsolationLevel = enum {
    read_committed,
    repeatable_read,
    serializable,
};

/// EXPLAIN statement.
pub const ExplainStmt = struct {
    stmt: *const Stmt,
    options: Options = .{},

    pub const Format = enum { text, json, yaml, xml };

    pub const Options = struct {
        /// Whether to run the statement, and to tell what it did.
        analyze: bool = false,
        verbose: bool = false,
        costs: bool = true,
        /// Null for what ANALYZE says.
        timing: ?bool = null,
        summary: ?bool = null,
        format: Format = .text,

        pub fn isTimed(self: *const Options) bool {
            return self.analyze and self.timing orelse true;
        }

        pub fn hasSummary(self: *const Options) bool {
            return self.summary orelse self.analyze;
        }
    };
};

/// A table of VACUUM or ANALYZE. ANALYZE looks at all columns, whichever the statement names.
pub const MaintainedTable = struct {
    name: []const u8,
    columns: []const []const u8 = &.{},
};

/// VACUUM, for all tables if it names none.
pub const VacuumStmt = struct {
    tables: []const MaintainedTable = &.{},
    analyzes: bool = false,
};

/// ANALYZE looks at the rows of tables for the planner. Without tables, it is for all of them.
pub const AnalyzeStmt = struct {
    tables: []const MaintainedTable = &.{},
};

/// CLUSTER, for all tables if it names none.
pub const ClusterStmt = struct {
    table: ?[]const u8 = null,
    index: ?[]const u8 = null,
};

/// Whom a LOCK TABLE keeps out. One transaction at a time can write, and those that read never
/// wait, so the eight modes of PostgreSQL come down to these.
pub const LockMode = enum { nobody, writers };

pub const LockStmt = struct {
    tables: []const []const u8,
    mode: LockMode,
    is_nowait: bool,
};

/// REINDEX statement: rebuild indexes to reclaim space and fix corruption.
pub const ReindexStmt = union(enum) {
    /// REINDEX INDEX <index_name>
    index: []const u8,
    /// REINDEX TABLE <table_name>
    table: []const u8,
    /// REINDEX SCHEMA <schema_name>
    schema: []const u8,
    /// REINDEX DATABASE
    database,
};

/// WITH CHECK OPTION type for updatable views.
pub const CheckOption = enum(u2) {
    none = 0,
    local = 1,
    cascaded = 2,
};

/// What `WITH (...)` and WITH CHECK OPTION say about a view. The bits are in the database file.
pub const ViewOptions = packed struct(u8) {
    check: CheckOption = .none,
    /// The conditions of a query cannot look at rows that the view leaves out. That is so for
    /// every view here, see `push_down.isSafe`.
    security_barrier: Choice = .usual,
    /// The view reads its tables for whoever reads the view, and not for its owner.
    security_invoker: Choice = .usual,
    _: u2 = 0,

    pub const Choice = enum(u2) { usual = 0, off = 1, on = 2 };

    /// Null if no version wrote such a byte.
    pub fn ofByte(byte: u8) ?ViewOptions {
        const parts: [4]u2 = @bitCast(byte);
        for (parts[0..3]) |part| if (part == 3) return null;
        return if (parts[3] == 0) @bitCast(byte) else null;
    }
};

/// The options that a list names, each with what it gets.
pub const ViewChange = struct {
    check: ?CheckOption = null,
    security_barrier: ?ViewOptions.Choice = null,
    security_invoker: ?ViewOptions.Choice = null,

    pub fn applyTo(self: *const ViewChange, options: *ViewOptions) void {
        inline for (@typeInfo(ViewChange).@"struct".field_names) |name| {
            if (@field(self, name)) |wanted| @field(options, name) = wanted;
        }
    }
};

/// CREATE VIEW statement.
pub const CreateViewStmt = struct {
    name: []const u8,
    /// The SELECT query that defines the view.
    select: SelectStmt,
    /// CREATE OR REPLACE VIEW
    or_replace: bool = false,
    /// IF NOT EXISTS
    if_not_exists: bool = false,
    /// Optional column aliases for the view.
    column_names: []const []const u8 = &.{},
    /// WITH [LOCAL | CASCADED] CHECK OPTION
    options: ViewOptions = .{},
    /// Whether it is a temporary one only because it reads something temporary.
    becomes_temporary: bool = false,
};

/// ALTER INDEX ... RENAME TO.
pub const AlterIndexStmt = struct {
    name: []const u8,
    if_exists: bool = false,
    /// Null for what changes nothing here (`storage_option.zig`).
    new_name: ?[]const u8 = null,
    /// ATTACH PARTITION, with the index of the partition.
    part: ?[]const u8 = null,
};

/// ALTER ... OWNER TO.
pub const AlterOwnerStmt = struct {
    kind: Kind,
    name: []const u8,
    /// Those of a function, if the statement names them.
    parameters: ?[]const FunctionParam = null,
    if_exists: bool = false,
    owner: []const u8,

    pub const Kind = enum {
        table,
        view,
        materialized_view,
        sequence,
        index,
        function,
        procedure,
        aggregate,
        /// ALTER ROUTINE: any of these.
        routine,
        type,
        domain,
        schema,
        database,
    };
};

/// COMMENT ON.
pub const CommentStmt = struct {
    kind: Kind,
    name: []const u8,
    /// Empty for the object itself.
    column: []const u8 = "",
    /// The table of a constraint, a trigger or a policy, or the domain of a constraint.
    owner: []const u8 = "",
    /// Those of a function, if the statement names them.
    parameters: ?[]const FunctionParam = null,
    /// The types of a cast.
    cast: ?CastPair = null,
    /// Null takes the comment away.
    text: ?[]const u8,

    pub const Kind = enum {
        table,
        column,
        view,
        materialized_view,
        index,
        sequence,
        schema,
        function,
        procedure,
        aggregate,
        routine,
        type,
        domain,
        constraint,
        domain_constraint,
        trigger,
        policy,
        extension,
        cast,
    };
};

/// The types of a cast.
pub const CastPair = struct { source: TypeName, target: TypeName };

/// Where a cast is used without somebody asking for it. The letters are those of `pg_cast`.
pub const CastContext = enum(u8) { explicit = 'e', assignment = 'a', implicit = 'i' };

/// See `own_cast.zig`.
pub const CastStmt = union(enum) {
    create: Create,
    drop: Drop,

    pub const Create = struct { pair: CastPair, method: Method, context: CastContext };

    pub const Method = union(enum) {
        /// WITH FUNCTION
        function: Function,
        /// WITHOUT FUNCTION
        binary,
        /// WITH INOUT
        text,
    };

    pub const Function = struct {
        name: []const u8,
        /// Null if the statement has none.
        parameters: ?[]const FunctionParam,
    };

    pub const Drop = struct {
        /// Null with IF EXISTS if one of the types is not there.
        pair: ?CastPair,
        missing_type: []const u8 = "",
        is_cascade: bool = false,
        if_exists: bool,
    };
};

pub const ExtensionStmt = union(enum) {
    create: Create,
    /// Null for the newest version.
    update: struct { name: []const u8, version: ?[]const u8 },
    move: struct { name: []const u8, schema: []const u8 },
    drop: DropStmt,

    pub const Create = struct {
        name: []const u8,
        if_not_exists: bool,
        schema: ?[]const u8 = null,
        version: ?[]const u8 = null,
    };
};

/// CREATE, ALTER and DROP SCHEMA.
pub const SchemaStmt = union(enum) {
    create: struct {
        name: []const u8,
        if_not_exists: bool,
        /// Null for the one who makes it.
        owner: ?[]const u8 = null,
    },
    rename: NewName,
    drop: DropStmt,
};

/// CREATE TYPE AS ENUM, or CREATE TYPE AS with the fields of a row.
pub const CreateTypeStmt = struct {
    name: []const u8,
    /// The labels of an ENUM.
    values: []const []const u8 = &.{},
    /// Those of a row, or null for an ENUM.
    fields: ?[]const NamedType = null,
};

/// A field of a row and its type.
pub const NamedType = struct { name: []const u8, type: TypeName };

/// ALTER TYPE of an ENUM or of a row. Its name is the one before the statement.
pub const AlterTypeStmt = struct {
    name: []const u8,
    action: Action,

    pub const Action = union(enum) {
        add_value: struct {
            label: []const u8,
            if_not_exists: bool = false,
            /// Null for the end of the list.
            beside: ?struct { label: []const u8, is_before: bool } = null,
        },
        rename_value: NewName,
        change_fields: []const FieldChange,
        rename_field: NewName,
        rename: []const u8,
        /// SET SCHEMA, with the whole new name.
        move_to: []const u8,
    };

    pub const FieldChange = union(enum) {
        add: NamedType,
        drop: struct { name: []const u8, if_exists: bool, cascade: bool },
        retype: NamedType,
    };
};

/// CREATE DOMAIN statement.
pub const CreateDomainStmt = struct {
    name: []const u8,
    base: TypeName,
    /// NOT NULL, a CHECK and a DEFAULT.
    constraints: []const ColumnConstraint = &.{},
};

pub const AlterDomainStmt = struct {
    name: []const u8,
    action: Action,

    pub const Action = union(enum) {
        /// Null for DROP DEFAULT.
        set_default: ?@FieldType(ColumnRule, "default"),
        set_not_null: bool,
        /// A CHECK, or NOT NULL.
        add_constraint: ColumnConstraint,
        drop_constraint: DroppedPart,
        rename_constraint: NewName,
        validate_constraint: []const u8,
        rename: []const u8,
        /// SET SCHEMA, with the whole new name.
        move_to: []const u8,
    };
};

/// Whether a parameter of a function gets a value from the call, and gives one back. The numbers
/// are in the catalog.
pub const ParameterMode = enum(u8) {
    in = 0,
    out = 1,
    inout = 2,
    /// An array of all values that a call has from this place on.
    variadic = 3,
    /// A column of RETURNS TABLE.
    table = 4,

    /// Whether a call has a value for it.
    pub fn isInput(self: ParameterMode) bool {
        return self != .out and self != .table;
    }

    /// Whether the result has a column for it.
    pub fn isOutput(self: ParameterMode) bool {
        return self == .out or self == .inout or self == .table;
    }
};

/// Function parameter definition.
pub const FunctionParam = struct {
    /// Empty if it has none.
    name: []const u8,
    type: TypeName,
    mode: ParameterMode = .in,
    /// Empty if a call has to give a value.
    default_sql: []const u8 = "",
};

/// What a function gives, which RETURNS says, or the OUT parameters.
pub const FunctionReturn = struct {
    /// Any number of rows, and not one.
    is_set: bool = false,
    kind: Kind,

    pub const Kind = union(enum) {
        value: TypeName,
        /// A row of this table.
        row: []const u8,
        /// A row with the columns of the OUT parameters. If there are none, a call says which
        /// columns it has.
        record,
        /// void
        nothing,
        trigger,
    };
};

/// Function volatility category.
pub const FunctionVolatility = enum {
    immutable, // Same input always gives same output, no side effects
    stable, // Same input gives same output within a transaction
    vol, // Output can vary, has side effects (volatile)
};

/// CREATE FUNCTION statement.
pub const CreateFunctionStmt = struct {
    name: []const u8,
    /// All of them, and the columns of RETURNS TABLE behind them.
    parameters: []const FunctionParam = &.{},
    returns: FunctionReturn,
    language: []const u8,
    body: []const u8,
    volatility: FunctionVolatility = .vol,
    /// STRICT, or RETURNS NULL ON NULL INPUT.
    is_strict: bool = false,
    /// `SET name = value`, for the time of a call.
    settings: []const SettingChange = &.{},
    /// SECURITY DEFINER.
    is_definer: bool = false,
    or_replace: bool = false,
    /// CREATE PROCEDURE. `returns` is a record if it has OUT parameters, and nothing otherwise.
    is_procedure: bool = false,
    /// CREATE AGGREGATE, which has neither a body nor `returns`.
    aggregate: ?*const AggregateDefinition = null,
};

/// What CREATE AGGREGATE says of a function. See `own_aggregate.zig`.
pub const AggregateDefinition = struct {
    /// SFUNC: gets the state and the arguments of a row, and gives the next state.
    step: ?[]const u8 = null,
    /// STYPE
    state: ?TypeName = null,
    /// FINALFUNC: makes the result of the last state.
    final: ?[]const u8 = null,
    /// FINALFUNC_EXTRA: the function gets a NULL for each argument too.
    has_extra: bool = false,
    final_changes: FinalChanges = .none,
    /// INITCOND
    initial: ?[]const u8 = null,
    /// What changes nothing here, such as COMBINEFUNC.
    others: []const Option = &.{},
    /// The names of what nobody knows.
    unknown: []const []const u8 = &.{},

    pub const Option = struct { name: []const u8, value: []const u8 };

    /// FINALFUNC_MODIFY: what the function does to the state.
    pub const FinalChanges = enum {
        none,
        shareable,
        all,

        /// In the statement.
        pub fn word(self: FinalChanges) []const u8 {
            return switch (self) {
                .none => "read_only",
                .shareable => "shareable",
                .all => "read_write",
            };
        }

        /// In the system table `pg_aggregate`.
        pub fn letter(self: FinalChanges) []const u8 {
            return switch (self) {
                .none => "r",
                .shareable => "s",
                .all => "w",
            };
        }
    };
};

/// CALL
pub const CallStmt = struct {
    name: []const u8,
    /// For the first parameters of the procedure, those with OUT too.
    args: []const *const Expr,
    overload: Overload = .only,
};

const ExtensionFunction = @import("system_function.zig").Function;

/// Which one of the functions of a user with a name a call means, see `overload.zig`.
pub const Overload = union(enum) {
    /// There is only one, or it is none of a user.
    only,
    /// The types of the arguments decide it.
    open,
    /// The name in the catalog.
    one: []const u8,

    /// The name in the catalog of the function that a call with the name means, as far as it is
    /// known.
    pub fn nameFor(self: Overload, name: []const u8) []const u8 {
        return if (self == .one) self.one else name;
    }
};

/// What DROP FUNCTION and the like name.
pub const RoutineKind = enum {
    /// An aggregate too.
    function,
    procedure,
    aggregate,
    /// Either of them.
    routine,
};

/// DROP FUNCTION, DROP PROCEDURE and DROP ROUTINE
pub const DropFunctionStmt = struct {
    kind: RoutineKind = .function,
    functions: []const Named,
    if_exists: bool = false,
    is_cascade: bool = false,

    pub const Named = struct {
        name: []const u8,
        /// Null if the statement does not have them.
        parameters: ?[]const FunctionParam = null,
        /// `name` is the one in the catalog, see `overload.zig`.
        is_exact: bool = false,
    };
};

/// ALTER FUNCTION, PROCEDURE or ROUTINE, apart from OWNER TO.
pub const AlterFunctionStmt = struct {
    kind: RoutineKind,
    name: []const u8,
    /// Null if the statement does not have them.
    parameters: ?[]const FunctionParam,
    action: Action,

    pub const Action = union(enum) {
        /// RENAME TO or SET SCHEMA, with the whole name that comes of it.
        rename: []const u8,
        change: Change,
    };

    /// What is null stays as it is.
    pub const Change = struct {
        volatility: ?FunctionVolatility = null,
        is_strict: ?bool = null,
        /// SET and RESET, in the order of the statement.
        settings: []const SettingChange = &.{},
        is_definer: ?bool = null,
    };
};

/// Trigger timing: when the trigger fires relative to the event.
pub const TriggerTiming = enum {
    before, // BEFORE INSERT/UPDATE/DELETE
    after, // AFTER INSERT/UPDATE/DELETE
    instead_of, // INSTEAD OF (for views)
};

/// Trigger event: what operation causes the trigger to fire.
pub const TriggerEvent = enum {
    insert,
    update,
    delete,
    truncate,
};

/// Trigger level: per-row or per-statement.
pub const TriggerLevel = enum {
    row, // FOR EACH ROW
    statement, // FOR EACH STATEMENT
};

/// CREATE TRIGGER statement.
pub const CreateTriggerStmt = struct {
    name: []const u8,
    table_name: []const u8,
    timing: TriggerTiming,
    events: std.EnumSet(TriggerEvent),
    /// Columns for UPDATE OF clause (empty for other events)
    update_columns: []const []const u8 = &.{},
    /// Behind REFERENCING.
    transition: TransitionNames = .{},
    level: TriggerLevel = .row,
    /// Null without the word CONSTRAINT.
    constraint: ?TriggerConstraint = null,
    /// WHEN (condition) clause
    when_condition: ?*const Expr = null,
    /// Source text of WHEN condition
    when_condition_sql: ?[]const u8 = null,
    action: TriggerAction,
    or_replace: bool = false,
};

/// `CREATE CONSTRAINT TRIGGER`
pub const TriggerConstraint = struct {
    flags: ConstraintFlags = .{},
    /// The table behind FROM, which has no effect. Empty without one.
    from: []const u8 = "",
};

/// What a trigger calls the tables with the rows of its statement, as they were and as they are.
/// Empty for one that it does not have.
pub const TransitionNames = struct {
    old: []const u8 = "",
    new: []const u8 = "",

    pub fn isEmpty(self: TransitionNames) bool {
        return self.old.len == 0 and self.new.len == 0;
    }

    pub fn eql(self: TransitionNames, other: TransitionNames) bool {
        return std.mem.eql(u8, self.old, other.old) and std.mem.eql(u8, self.new, other.new);
    }
};

/// What a trigger does.
pub const TriggerAction = union(enum) {
    /// `AS 'INSERT ...; UPDATE ...'`, which only this database has.
    statements: []const u8,
    /// `EXECUTE FUNCTION name('argument', ...)`
    function: struct { name: []const u8, arguments: []const []const u8 },
};

/// DROP TRIGGER statement.
pub const DropTriggerStmt = struct {
    name: []const u8,
    table_name: ?[]const u8 = null, // Optional; some DBs require it
    if_exists: bool = false,
};

/// ALTER TRIGGER statement (ENABLE/DISABLE).
pub const AlterTriggerStmt = struct {
    name: []const u8,
    table_name: ?[]const u8 = null,
    change: union(enum) { enable, disable, rename: []const u8 },
};

/// Role options for CREATE/ALTER ROLE.
pub const RoleOptions = struct {
    login: ?bool = null, // LOGIN or NOLOGIN
    superuser: ?bool = null, // SUPERUSER or NOSUPERUSER
    createdb: ?bool = null, // CREATEDB or NOCREATEDB
    createrole: ?bool = null, // CREATEROLE or NOCREATEROLE
    inherit: ?bool = null, // INHERIT or NOINHERIT
    replication: ?bool = null, // REPLICATION or NOREPLICATION
    bypassrls: ?bool = null, // BYPASSRLS or NOBYPASSRLS
    connection_limit: ?i32 = null, // CONNECTION LIMIT count
    /// PASSWORD 'password', and later what the file has in its place.
    password: ?[]const u8 = null,
    has_no_password: bool = false, // PASSWORD NULL
    valid_until: ?[]const u8 = null, // VALID UNTIL 'timestamp'

    /// The roles that a new one belongs to, and those that belong to it.
    in_roles: ?[]const []const u8 = null,
    members: ?[]const []const u8 = null,
    admins: ?[]const []const u8 = null,
};

/// CREATE ROLE statement.
pub const CreateRoleStmt = struct {
    name: []const u8,
    options: RoleOptions = .{},
    or_replace: bool = false,
};

/// DROP ROLE, DROP USER or DROP GROUP.
pub const DropRoleStmt = struct {
    names: []const []const u8,
    if_exists: bool = false,
};

/// ALTER ROLE statement.
pub const AlterRoleStmt = struct {
    name: []const u8,
    options: RoleOptions = .{},
    new_name: ?[]const u8 = null,
};

/// ALTER ROLE ... {SET | RESET} and ALTER DATABASE ... {SET | RESET}
pub const StoredSettingStmt = struct {
    /// Null for ALL and for ALTER DATABASE.
    role: ?[]const u8,
    /// The one that the statement names, if it does.
    database: ?[]const u8 = null,
    alters_database: bool = false,
    change: SettingChange,
};

/// SET or RESET of settings that a role, the database or a function has.
pub const SettingChange = union(enum) {
    set: SetStmt,
    /// The setting that takes the value that it has in the session.
    from_current: []const u8,
    /// RESET, or null for RESET ALL.
    reset: ?[]const u8,
};

/// GRANT and REVOKE for something of the database. An empty name of a role is PUBLIC.
pub const GrantStmt = struct {
    is_grant: bool,
    privileges: []const Privilege,
    target: GrantTarget,
    grantees: []const []const u8,
    /// GRANT ... WITH GRANT OPTION, or REVOKE GRANT OPTION FOR.
    is_for_option: bool = false,
    granted_by: ?[]const u8 = null,

    pub const Privilege = struct {
        /// Empty for ALL.
        name: []const u8,
        /// Those of a table. Without them, it is for the object.
        columns: ?[]const []const u8 = null,
    };
};

pub const GrantTarget = struct {
    kind: Kind,
    /// ALL TABLES IN SCHEMA and the like. The names are those of the schemas then.
    is_whole_schema: bool = false,
    objects: []const Object,

    pub const Kind = enum {
        table,
        sequence,
        database,
        domain,
        type,
        function,
        procedure,
        routine,
        language,
        schema,
        tablespace,
    };

    pub const Object = struct {
        name: []const u8,
        /// Of a function, if they stand there.
        parameters: ?[]const FunctionParam = null,
    };
};

/// GRANT role TO member, and REVOKE role FROM member.
pub const GrantRoleStmt = struct {
    is_grant: bool,
    roles: []const []const u8,
    members: []const []const u8,
    /// WITH ADMIN, or REVOKE ADMIN OPTION FOR.
    admin: ?bool = null,
    granted_by: ?[]const u8 = null,
    /// Whether it is an ALTER GROUP.
    is_alter: bool = false,
};

/// ALTER DEFAULT PRIVILEGES. The target of `grant` has a kind, but no objects.
pub const DefaultPrivilegesStmt = struct {
    /// Whose new objects it is about. Without them, those of the user.
    roles: []const []const u8 = &.{},
    schemas: []const []const u8 = &.{},
    grant: GrantStmt,
};

/// DROP OWNED BY, or with a new role, REASSIGN OWNED BY.
pub const OwnedStmt = struct {
    roles: []const []const u8,
    new_role: ?[]const u8 = null,
    /// What needs the dropped objects goes too.
    cascade: bool = false,
};

/// Policy command type for CREATE POLICY
pub const PolicyCommand = enum {
    all, // default: applies to all commands
    select,
    insert,
    update,
    delete,
};

/// Policy type for CREATE POLICY
pub const PolicyType = enum {
    permissive, // default: OR logic with other policies
    restrictive, // AND logic with other policies
};

/// CREATE POLICY statement:
/// CREATE POLICY name ON table [AS {PERMISSIVE|RESTRICTIVE}]
/// [FOR {ALL|SELECT|INSERT|UPDATE|DELETE}] [USING (qual)] [WITH CHECK (with_check)]
pub const CreatePolicyStmt = struct {
    policy_name: []const u8,
    table_name: []const u8,
    policy_type: PolicyType = .permissive,
    command: PolicyCommand = .all,
    using_expr: ?Expr = null, // USING clause (for SELECT, UPDATE, DELETE)
    with_check_expr: ?Expr = null, // WITH CHECK clause (for INSERT, UPDATE)
    using_expr_sql: ?[]const u8 = null, // Serialized SQL text of USING expression
    with_check_expr_sql: ?[]const u8 = null, // Serialized SQL text of WITH CHECK expression
    /// Empty without TO. The empty name is PUBLIC.
    roles: []const []const u8 = &.{},
};

/// ALTER POLICY name ON table {RENAME TO new_name | [TO ...] [USING (...)] [WITH CHECK (...)]}
pub const AlterPolicyStmt = struct {
    /// What is not there stays as it is. The command and the type are those of the policy.
    change: CreatePolicyStmt,
    new_name: ?[]const u8 = null,
};

/// DROP POLICY statement: DROP POLICY [IF EXISTS] name ON table
pub const DropPolicyStmt = struct {
    policy_name: []const u8,
    table_name: []const u8,
    if_exists: bool = false,
};

pub const AlterColumnAction = union(enum) {
    set_default: SqlExpr,
    drop_default,
    set_not_null,
    drop_not_null,
    set_type: NewType,
    add_identity: IdentityColumn,
    /// The sequence of a column that numbers its rows, and what a statement may do beside it.
    set_identity: struct { kind: ?Identity = null, options: SequenceOptions = .{} },
    drop_identity: struct { if_exists: bool },
    /// A generated column gets a usual one, with the values that it has.
    drop_expression: struct { if_exists: bool },
    /// It says only how PostgreSQL stores the column (`storage_option.zig`).
    no_change,
};

// ── Sequences ──

/// What a statement says about a sequence. Null stands for nothing.
pub const SequenceOptions = struct {
    type: ?SequenceType = null,
    increment: ?i64 = null,
    min: ?Bound = null,
    max: ?Bound = null,
    start: ?i64 = null,
    restart: ?Restart = null,
    cycles: ?bool = null,
    cache: ?i64 = null,
    owner: ?Owner = null,
    /// Only for the sequence of a column.
    name: ?[]const u8 = null,

    pub const Bound = union(enum) { none, value: i64 };
    pub const Restart = union(enum) { at_start, at: i64 };
    pub const Owner = union(enum) { none, column: SequenceOwner };
};

pub const SequenceType = enum(u8) { smallint = 1, integer = 2, bigint = 3 };

/// The column that a sequence goes with.
pub const SequenceOwner = struct { table: []const u8, column: []const u8 };

pub const CreateSequenceStmt = struct {
    name: []const u8,
    if_not_exists: bool = false,
    options: SequenceOptions = .{},
};

pub const AlterSequenceStmt = struct {
    name: []const u8,
    if_exists: bool = false,
    change: union(enum) {
        options: SequenceOptions,
        rename_to: []const u8,
        /// SET SCHEMA, with the whole new name.
        move_to: []const u8,
    },
};

pub const DropSequenceStmt = struct {
    names: []const []const u8,
    if_exists: bool = false,
    cascade: bool = false,
};

/// An expression with its text.
pub const SqlExpr = struct { expr: *const Expr, sql: []const u8 };

pub const NewType = struct {
    type_name: TypeName,
    /// What gives the new value of each row, from all of its columns.
    using: ?SqlExpr = null,
};

pub const NewName = struct { old_name: []const u8, new_name: []const u8 };

pub const DroppedPart = struct {
    name: []const u8,
    if_exists: bool = false,
    cascade: bool = false,
};

/// FORCE is for the owner of the table. Here the policies hold for everybody anyway.
pub const RowSecurity = enum { enable, disable, force, no_force };

/// ENABLE or DISABLE TRIGGER
pub const TriggerSwitch = struct {
    /// Null for ALL and USER.
    name: ?[]const u8,
    is_enabled: bool,
};

pub const AlterTableAction = union(enum) {
    add_column: struct {
        col_def: ColumnDef,
        if_not_exists: bool = false,
    },
    add_constraint: TableConstraint,
    drop_column: DroppedPart,
    drop_constraint: DroppedPart,
    validate_constraint: []const u8,
    /// ALTER CONSTRAINT, which says when it is checked.
    alter_constraint: struct { name: []const u8, flags: ConstraintFlags },
    alter_column: struct {
        col_name: []const u8,
        action: AlterColumnAction,
    },
    row_security: RowSecurity,
    trigger: TriggerSwitch,
    /// OWNER TO
    owner: []const u8,
    /// It says only how PostgreSQL stores the rows (`storage_option.zig`).
    no_change,
    /// The index that PostgreSQL shall use for its storage has to be there.
    check_index: struct { name: []const u8, is_unique: bool = false },
    /// Of a view: `SET (check_option = local)`.
    set_view_options: ViewChange,
    add_key: KeyOfIndex,
    rename_column: NewName,
    rename_constraint: NewName,
    rename_to: []const u8,
    /// SET SCHEMA, with the whole new name.
    set_schema: []const u8,
    attach_partition: AttachedPartition,
    detach_partition: DetachedPartition,
};

/// `ADD CONSTRAINT name UNIQUE USING INDEX index`
pub const KeyOfIndex = struct {
    name: ?[]const u8,
    index: []const u8,
    is_primary: bool,
    flags: ConstraintFlags,
};

/// REFRESH MATERIALIZED VIEW
pub const RefreshStmt = struct {
    name: []const u8,
    is_concurrent: bool = false,
    has_data: bool = true,
};

/// ALTER TABLE, which is for views too, ALTER VIEW and ALTER MATERIALIZED VIEW.
pub const AlterTableStmt = struct {
    table_name: []const u8,
    /// Without its partitions: `ALTER TABLE ONLY t`.
    is_only: bool = false,
    /// What the statement calls it.
    kind: enum { table, view, materialized_view } = .table,
    if_exists: bool = false,
    actions: []const AlterTableAction,
};

/// SET statement: SET parameter_name = value | SET parameter_name TO value
pub const SetStmt = struct {
    parameter: []const u8,
    /// Null for DEFAULT.
    value: ?[]const u8,
    /// SET LOCAL
    is_local: bool = false,
};

/// SHOW statement: SHOW parameter_name | SHOW ALL
pub const ShowStmt = struct {
    parameter: ?[]const u8, // null means SHOW ALL
};

/// RESET statement: RESET parameter_name | RESET ALL
pub const ResetStmt = struct {
    parameter: ?[]const u8, // null means RESET ALL
};

/// What a session forgets with DISCARD.
pub const Discard = enum { all, plans, sequences, temporary };

/// COPY: rows of a file or a client into a table, or out of a table or a query.
pub const CopyDirection = enum { from, to };

pub const CopySource = union(enum) {
    /// All columns that are not generated if there are none in the list.
    table: struct { name: []const u8, columns: []const []const u8 },
    query: struct {
        select: *const SelectStmt,
        sql: []const u8,
        /// Where `sql` begins in the statement.
        start: usize,
    },
};

pub const CopyFormat = enum { csv, text, binary };

pub const CopyOptions = struct {
    format: CopyFormat = .csv,
    /// One byte.
    delimiter: u8 = ',',
    null_text: []const u8 = "",
    header: Header = .none,
    quote: u8 = '"',
    /// Stands before a quote in quotes, and before itself.
    escape: u8 = '"',
    force_quote: Columns = .{},
    /// The columns where a text without quotes that is the one for NULL is that text.
    force_not_null: Columns = .{},
    /// Those where it is NULL also in quotes.
    force_null: Columns = .{},

    /// `match` wants the names of the columns.
    pub const Header = enum { none, skip, match };

    pub const Columns = struct {
        names: []const []const u8 = &.{},
        has_all: bool = false,

        pub fn has(self: *const Columns, name: []const u8) bool {
            if (self.has_all) return true;
            return for (self.names) |each| {
                if (std.ascii.eqlIgnoreCase(each, name)) break true;
            } else false;
        }
    };
};

pub const CopyStmt = struct {
    source: CopySource,
    direction: CopyDirection,
    /// Null for STDIN and STDOUT: the client sends the data, or gets it.
    path: ?[]const u8,
    options: CopyOptions = .{},
    /// The condition for the rows that COPY FROM takes.
    where_sql: ?[]const u8 = null,
};

/// Top-level SQL statement.
pub const Stmt = union(enum) {
    select: SelectStmt,
    insert: InsertStmt,
    update: UpdateStmt,
    delete: DeleteStmt,
    merge: MergeStmt,
    create_table: CreateTableStmt,
    drop_table: DropStmt,
    refresh: RefreshStmt,
    drop_materialized_view: DropStmt,
    create_index: CreateIndexStmt,
    drop_index: DropStmt,
    alter_index: AlterIndexStmt,
    alter_owner: AlterOwnerStmt,
    comment: CommentStmt,
    transaction: TransactionStmt,
    explain: ExplainStmt,
    analyze: AnalyzeStmt,
    vacuum: VacuumStmt,
    cluster: ClusterStmt,
    lock: LockStmt,
    reindex: ReindexStmt,
    create_view: CreateViewStmt,
    drop_view: DropStmt,
    schema: SchemaStmt,
    /// CREATE, ALTER and DROP EXTENSION.
    extension: ExtensionStmt,
    /// CREATE and DROP CAST.
    cast: CastStmt,
    create_type: CreateTypeStmt,
    alter_type: AlterTypeStmt,
    drop_type: DropStmt,
    create_domain: CreateDomainStmt,
    alter_domain: AlterDomainStmt,
    drop_domain: DropStmt,
    create_function: CreateFunctionStmt,
    drop_function: DropFunctionStmt,
    alter_function: AlterFunctionStmt,
    create_trigger: CreateTriggerStmt,
    drop_trigger: DropTriggerStmt,
    /// DO, with the text of the block.
    do_block: []const u8,
    call: CallStmt,
    alter_trigger: AlterTriggerStmt,
    create_role: CreateRoleStmt,
    drop_role: DropRoleStmt,
    alter_role: AlterRoleStmt,
    stored_setting: StoredSettingStmt,
    grant: GrantStmt,
    grant_role: GrantRoleStmt,
    default_privileges: DefaultPrivilegesStmt,
    owned: OwnedStmt,
    create_policy: CreatePolicyStmt,
    alter_policy: AlterPolicyStmt,
    drop_policy: DropPolicyStmt,
    alter_table: AlterTableStmt,
    set: SetStmt,
    show: ShowStmt,
    reset: ResetStmt,
    discard: Discard,
    channel: ChannelStmt,
    declare_cursor: DeclareStmt,
    fetch: FetchStmt,
    /// Null for all cursors.
    close_cursor: struct { name: ?[]const u8 },
    prepare: PrepareStmt,
    execute: ExecuteStmt,
    deallocate: DeallocateStmt,
    copy: CopyStmt,
    truncate: TruncateStmt,
    create_sequence: CreateSequenceStmt,
    alter_sequence: AlterSequenceStmt,
    drop_sequence: DropSequenceStmt,
    checkpoint,
    /// DROP DATABASE IF EXISTS, with the name of one that is not there.
    drop_database: []const u8,

    pub fn deinit(self: *const Stmt, allocator: Allocator) void {
        _ = self;
        _ = allocator;
        // AST nodes are allocated in an arena; no individual deallocation needed.
    }

    /// The words that the statement begins with, for errors.
    pub fn command(self: *const Stmt) []const u8 {
        return switch (self.*) {
            .select => |*select| {
                const clauses = select.locking_clauses;
                return if (clauses.len == 0) "SELECT" else switch (clauses[0].strength) {
                    .update => "SELECT FOR UPDATE",
                    .no_key_update => "SELECT FOR NO KEY UPDATE",
                    .share => "SELECT FOR SHARE",
                    .key_share => "SELECT FOR KEY SHARE",
                };
            },
            .create_table => |*create| if (create.view_text.len > 0)
                "CREATE MATERIALIZED VIEW"
            else if (create.as_select != null) "CREATE TABLE AS" else "CREATE TABLE",
            .copy => |*copy| if (copy.direction == .from) "COPY FROM" else "COPY TO",
            .refresh => "REFRESH MATERIALIZED VIEW",
            .truncate => "TRUNCATE TABLE",
            .schema => |own| switch (own) {
                .create => "CREATE SCHEMA",
                .rename => "ALTER SCHEMA",
                .drop => "DROP SCHEMA",
            },
            .extension => |own| switch (own) {
                .create => "CREATE EXTENSION",
                .update, .move => "ALTER EXTENSION",
                .drop => "DROP EXTENSION",
            },
            .do_block => "DO",
            .alter_owner => |*own| switch (own.kind) {
                inline else => |kind| "ALTER " ++ comptime &wordsOf(@tagName(kind)),
            },
            .stored_setting => "ALTER ... SET",
            .default_privileges => "ALTER DEFAULT PRIVILEGES",
            .owned => |*own| if (own.new_role == null) "DROP OWNED" else "REASSIGN OWNED",
            .lock => "LOCK TABLE",
            .declare_cursor => "DECLARE CURSOR",
            inline else => |_, tag| &comptime wordsOf(@tagName(tag)),
        };
    }

    /// `create_table` as `CREATE TABLE`.
    fn wordsOf(comptime name: []const u8) [name.len]u8 {
        @setEvalBranchQuota(10_000);
        var words: [name.len]u8 = @splat(' ');
        for (&words, name) |*to, from| to.* = if (from == '_') ' ' else std.ascii.toUpper(from);
        return words;
    }

    /// The query of CREATE TABLE AS.
    pub fn ownQuery(self: *const Stmt) ?*const SelectStmt {
        if (self.* == .declare_cursor) return self.declare_cursor.query;
        if (self.* != .create_table or self.create_table.view_text.len > 0) return null;
        return self.create_table.as_select;
    }

    /// The RETURNING of a statement that changes rows, or null.
    pub fn returning(self: *const Stmt) ?[]const ResultColumn {
        return switch (self.*) {
            inline .insert, .update, .delete, .merge => |*stmt| stmt.returning,
            else => null,
        };
    }
};

/// Arena-based AST allocator. All AST nodes live for the duration of a parse.
pub const AstArena = struct {
    arena: std.heap.ArenaAllocator,
    /// What somebody else owns, and has to keep as long as this has what it has.
    loans: ?*Loan = null,

    const Loan = struct {
        thing: *anyopaque,
        giveBack: *const fn (*anyopaque) void,
        next: ?*Loan,
    };

    pub fn init(backing: Allocator) AstArena {
        return .{
            .arena = std.heap.ArenaAllocator.init(backing),
        };
    }

    pub fn deinit(self: *AstArena) void {
        self.giveBack();
        self.arena.deinit();
    }

    /// Forgets everything, but keeps the memory.
    pub fn reset(self: *AstArena) void {
        self.giveBack();
        _ = self.arena.reset(.retain_capacity);
    }

    /// How many bytes it has.
    pub fn memory(self: *const AstArena) usize {
        return self.arena.queryCapacity();
    }

    /// `T.release` is called when nothing here can refer to `thing` any more.
    pub fn borrow(self: *AstArena, comptime T: type, thing: *T) Allocator.Error!void {
        const Release = struct {
            fn giveBack(given: *anyopaque) void {
                T.release(@ptrCast(@alignCast(given)));
            }
        };
        const loan = try self.arena.allocator().create(Loan);
        loan.* = .{ .thing = thing, .giveBack = Release.giveBack, .next = self.loans };
        self.loans = loan;
    }

    fn giveBack(self: *AstArena) void {
        var next = self.loans;
        while (next) |loan| : (next = loan.next) loan.giveBack(loan.thing);
        self.loans = null;
    }

    pub fn allocator(self: *AstArena) Allocator {
        return self.arena.allocator();
    }

    /// Create a single AST node.
    pub fn create(self: *AstArena, comptime T: type, value: T) !*const T {
        const ptr = try self.arena.allocator().create(T);
        ptr.* = value;
        return ptr;
    }

    /// Duplicate a slice into the arena.
    pub fn dupeSlice(self: *AstArena, comptime T: type, items: []const T) ![]const T {
        return self.arena.allocator().dupe(T, items);
    }
};

// Tests

test "AstArena basic allocation" {
    var ast_arena = AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();

    const expr = try ast_arena.create(Expr, .{ .integer_literal = 42 });
    try std.testing.expectEqual(@as(i64, 42), expr.integer_literal);
}

test "AstArena creates expression tree" {
    var ast_arena = AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();

    const left = try ast_arena.create(Expr, .{ .integer_literal = 1 });
    const right = try ast_arena.create(Expr, .{ .integer_literal = 2 });
    const add = try ast_arena.create(Expr, .{ .binary_op = .{
        .op = .add,
        .left = left,
        .right = right,
    } });

    try std.testing.expectEqual(BinaryOp.add, add.binary_op.op);
    try std.testing.expectEqual(@as(i64, 1), add.binary_op.left.integer_literal);
    try std.testing.expectEqual(@as(i64, 2), add.binary_op.right.integer_literal);
}

test "SelectStmt default values" {
    const stmt = SelectStmt{};
    try std.testing.expect(!stmt.distinct);
    try std.testing.expectEqual(@as(usize, 0), stmt.columns.len);
    try std.testing.expect(stmt.from == null);
    try std.testing.expect(stmt.where == null);
}

test "Stmt union select" {
    var ast_arena = AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();

    const col_ref = try ast_arena.create(Expr, .{ .column_ref = .{ .name = "id" } });
    const columns = try ast_arena.dupeSlice(ResultColumn, &.{
        .{ .expr = .{ .value = col_ref } },
    });

    const stmt = Stmt{ .select = .{
        .columns = columns,
        .from = try ast_arena.create(TableRef, .{
            .table_name = .{ .name = "users" },
        }),
    } };

    switch (stmt) {
        .select => |s| {
            try std.testing.expectEqual(@as(usize, 1), s.columns.len);
            try std.testing.expectEqualStrings("users", s.from.?.table_name.name);
        },
        else => unreachable,
    }
}

test "CreateTableStmt with columns" {
    const stmt = CreateTableStmt{
        .name = "users",
        .columns = &.{
            .{
                .name = "id",
                .data_type = .type_integer,
                .constraints = &.{
                    .{ .rule = .{ .primary_key = .{} } },
                },
            },
            .{
                .name = "name",
                .data_type = .type_text,
                .constraints = &.{
                    .{ .rule = .not_null },
                },
            },
        },
    };

    try std.testing.expectEqualStrings("users", stmt.name);
    try std.testing.expectEqual(@as(usize, 2), stmt.columns.len);
    try std.testing.expectEqualStrings("id", stmt.columns[0].name);
    try std.testing.expectEqual(DataType.type_integer, stmt.columns[0].data_type.?);
}

test "Expr unary and binary ops" {
    var ast_arena = AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();

    const inner = try ast_arena.create(Expr, .{ .integer_literal = 5 });
    const neg = try ast_arena.create(Expr, .{ .unary_op = .{
        .op = .negate,
        .operand = inner,
    } });

    try std.testing.expectEqual(UnaryOp.negate, neg.unary_op.op);
    try std.testing.expectEqual(@as(i64, 5), neg.unary_op.operand.integer_literal);
}

test "InsertStmt with values" {
    const stmt = InsertStmt{
        .table = "users",
        .columns = &.{ "id", "name" },
    };

    try std.testing.expectEqualStrings("users", stmt.table);
    try std.testing.expectEqual(@as(usize, 2), stmt.columns.?.len);
}

test "DataType enum" {
    const t: DataType = .type_integer;
    try std.testing.expect(t == .type_integer);
}

test "BinaryOp covers all arithmetic" {
    const ops = [_]BinaryOp{ .add, .subtract, .multiply, .divide, .modulo };
    try std.testing.expectEqual(@as(usize, 5), ops.len);
}

test "SetOpType enum and SetOperation struct" {
    var ast_arena = AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();

    const right_select = try ast_arena.create(SelectStmt, .{});
    const set_op = try ast_arena.create(SetOperation, .{
        .op = .@"union",
        .right = right_select,
    });

    const stmt = SelectStmt{
        .set_operation = set_op,
    };
    try std.testing.expect(stmt.set_operation != null);
    try std.testing.expectEqual(SetOpType.@"union", stmt.set_operation.?.op);

    // Test all set op types
    try std.testing.expect(SetOpType.union_all != SetOpType.@"union");
    try std.testing.expect(SetOpType.intersect != SetOpType.except);
}

test "WindowFunction expression" {
    var ast_arena = AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();

    // ROW_NUMBER() OVER (PARTITION BY dept ORDER BY salary DESC)
    const dept_ref = try ast_arena.create(Expr, .{ .column_ref = .{ .name = "dept" } });
    const salary_ref = try ast_arena.create(Expr, .{ .column_ref = .{ .name = "salary" } });
    const partition_by = try ast_arena.dupeSlice(*const Expr, &.{dept_ref});
    const order_by = try ast_arena.dupeSlice(OrderByItem, &.{
        .{ .expr = salary_ref, .direction = .desc },
    });

    const wf = try ast_arena.create(Expr, .{ .window_function = .{
        .name = "row_number",
        .partition_by = partition_by,
        .order_by = order_by,
    } });

    try std.testing.expectEqualStrings("row_number", wf.window_function.name);
    try std.testing.expectEqual(@as(usize, 0), wf.window_function.args.len);
    try std.testing.expectEqual(@as(usize, 1), wf.window_function.partition_by.len);
    try std.testing.expectEqual(@as(usize, 1), wf.window_function.order_by.len);
    try std.testing.expectEqual(OrderDirection.desc, wf.window_function.order_by[0].direction);
    try std.testing.expect(wf.window_function.frame == null);
}

test "WindowFrameSpec" {
    var ast_arena = AstArena.init(std.testing.allocator);
    defer ast_arena.deinit();

    // ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    const frame = try ast_arena.create(WindowFrameSpec, .{
        .mode = .rows,
        .start = .unbounded_preceding,
        .end = .current_row,
    });

    try std.testing.expectEqual(WindowFrameMode.rows, frame.mode);
    try std.testing.expectEqual(WindowFrameBound.unbounded_preceding, frame.start);
    try std.testing.expectEqual(WindowFrameBound.current_row, frame.end);

    // ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING
    const one = try ast_arena.create(Expr, .{ .integer_literal = 1 });
    const frame2 = try ast_arena.create(WindowFrameSpec, .{
        .mode = .rows,
        .start = .{ .expr_preceding = one },
        .end = .{ .expr_following = one },
    });

    try std.testing.expectEqual(WindowFrameMode.rows, frame2.mode);
    switch (frame2.start) {
        .expr_preceding => |e| try std.testing.expectEqual(@as(i64, 1), e.integer_literal),
        else => unreachable,
    }
}

test "WindowDef named window" {
    const def = WindowDef{
        .name = "w",
    };
    try std.testing.expectEqualStrings("w", def.name);
    try std.testing.expectEqual(@as(usize, 0), def.partition_by.len);
    try std.testing.expectEqual(@as(usize, 0), def.order_by.len);
    try std.testing.expect(def.frame == null);
}

test "ColumnRule variants" {
    const c1: ColumnRule = .{ .primary_key = .{ .autoincrement = true } };
    const c2: ColumnRule = .not_null;
    const c3: ColumnRule = .{ .unique = .{} };

    switch (c1) {
        .primary_key => |pk| try std.testing.expect(pk.autoincrement),
        else => unreachable,
    }
    switch (c2) {
        .not_null => {},
        else => unreachable,
    }
    switch (c3) {
        .unique => {},
        else => unreachable,
    }
}

test "JSON binary operators" {
    // Verify JSON operators are valid BinaryOp variants by using them in a switch
    const op: BinaryOp = .json_extract;
    switch (op) {
        .json_extract,
        .json_extract_text,
        .json_contains,
        .json_contained_by,
        .json_key_exists,
        .json_any_key_exists,
        .json_all_keys_exist,
        .json_path_extract,
        .json_path_extract_text,
        .json_delete_path,
        => {},
        else => {},
    }

    // Test that all JSON operators can be assigned
    const ops = [_]BinaryOp{
        .json_extract,
        .json_extract_text,
        .json_contains,
        .json_contained_by,
        .json_key_exists,
        .json_any_key_exists,
        .json_all_keys_exist,
        .json_path_extract,
        .json_path_extract_text,
        .json_delete_path,
    };
    try std.testing.expectEqual(@as(usize, 10), ops.len);
}

test "DropTriggerStmt with table name" {
    const stmt = DropTriggerStmt{
        .name = "audit_trigger",
        .table_name = "users",
        .if_exists = true,
    };

    try std.testing.expectEqualStrings("audit_trigger", stmt.name);
    try std.testing.expectEqualStrings("users", stmt.table_name.?);
    try std.testing.expect(stmt.if_exists);
}

test "AlterTriggerStmt ENABLE" {
    const stmt = AlterTriggerStmt{
        .name = "check_constraint",
        .table_name = "orders",
        .change = .enable,
    };

    try std.testing.expectEqualStrings("check_constraint", stmt.name);
    try std.testing.expect(stmt.change == .enable);
}

test "CreatePolicyStmt default permissive all" {
    const stmt = CreatePolicyStmt{
        .policy_name = "policy1",
        .table_name = "users",
        .using_expr = null,
        .with_check_expr = null,
    };

    try std.testing.expectEqualStrings("policy1", stmt.policy_name);
    try std.testing.expectEqualStrings("users", stmt.table_name);
    try std.testing.expectEqual(PolicyType.permissive, stmt.policy_type);
    try std.testing.expectEqual(PolicyCommand.all, stmt.command);
    try std.testing.expect(stmt.using_expr == null);
    try std.testing.expect(stmt.with_check_expr == null);
}

test "CreatePolicyStmt restrictive select with using" {
    const using_expr = Expr{ .integer_literal = 1 };
    const stmt = CreatePolicyStmt{
        .policy_name = "select_policy",
        .table_name = "documents",
        .policy_type = .restrictive,
        .command = .select,
        .using_expr = using_expr,
        .with_check_expr = null,
    };

    try std.testing.expectEqualStrings("select_policy", stmt.policy_name);
    try std.testing.expectEqualStrings("documents", stmt.table_name);
    try std.testing.expectEqual(PolicyType.restrictive, stmt.policy_type);
    try std.testing.expectEqual(PolicyCommand.select, stmt.command);
    try std.testing.expect(stmt.using_expr != null);
    try std.testing.expect(stmt.with_check_expr == null);
}

test "CreatePolicyStmt insert with check" {
    const check_expr = Expr{ .boolean_literal = true };
    const stmt = CreatePolicyStmt{
        .policy_name = "insert_check",
        .table_name = "posts",
        .command = .insert,
        .with_check_expr = check_expr,
    };

    try std.testing.expectEqualStrings("insert_check", stmt.policy_name);
    try std.testing.expectEqualStrings("posts", stmt.table_name);
    try std.testing.expectEqual(PolicyCommand.insert, stmt.command);
    try std.testing.expect(stmt.using_expr == null);
    try std.testing.expect(stmt.with_check_expr != null);
}

test "DropPolicyStmt without if exists" {
    const stmt = DropPolicyStmt{
        .policy_name = "old_policy",
        .table_name = "accounts",
    };

    try std.testing.expectEqualStrings("old_policy", stmt.policy_name);
    try std.testing.expectEqualStrings("accounts", stmt.table_name);
    try std.testing.expect(!stmt.if_exists);
}

test "DropPolicyStmt with if exists" {
    const stmt = DropPolicyStmt{
        .policy_name = "maybe_policy",
        .table_name = "logs",
        .if_exists = true,
    };

    try std.testing.expectEqualStrings("maybe_policy", stmt.policy_name);
    try std.testing.expectEqualStrings("logs", stmt.table_name);
    try std.testing.expect(stmt.if_exists);
}

test "AnalyzeStmt with table name" {
    const stmt: AnalyzeStmt = .{ .tables = &.{.{ .name = "users" }} };

    try std.testing.expectEqualStrings("users", stmt.tables[0].name);
    try std.testing.expectEqual(0, stmt.tables[0].columns.len);
}

test "AnalyzeStmt all tables" {
    const stmt = AnalyzeStmt{};

    try std.testing.expectEqual(0, stmt.tables.len);
}

test "ExplainStmt basic explain" {
    const select_stmt = SelectStmt{
        .columns = &[_]ResultColumn{},
        .from = null,
    };
    const stmt = Stmt{ .select = select_stmt };
    const explain_stmt = ExplainStmt{
        .stmt = &stmt,
    };

    try std.testing.expect(!explain_stmt.options.analyze);
    try std.testing.expect(!explain_stmt.options.hasSummary());
}

test "ExplainStmt with analyze option" {
    const select_stmt = SelectStmt{
        .columns = &[_]ResultColumn{},
        .from = null,
    };
    const stmt = Stmt{ .select = select_stmt };
    const explain_stmt = ExplainStmt{
        .stmt = &stmt,
        .options = .{ .analyze = true, .timing = false },
    };

    try std.testing.expect(explain_stmt.options.hasSummary());
    try std.testing.expect(!explain_stmt.options.isTimed());
}

test "EXISTS expression basic" {
    const subquery = SelectStmt{
        .columns = &[_]ResultColumn{},
        .from = null,
    };
    const exists_expr = Expr{
        .exists = .{
            .subquery = &subquery,
            .negated = false,
        },
    };

    try std.testing.expect(!exists_expr.exists.negated);
}

test "NOT EXISTS expression" {
    const subquery = SelectStmt{
        .columns = &[_]ResultColumn{},
        .from = null,
    };
    const not_exists_expr = Expr{
        .exists = .{
            .subquery = &subquery,
            .negated = true,
        },
    };

    try std.testing.expect(not_exists_expr.exists.negated);
}

test "ReindexStmt index variant" {
    const stmt = ReindexStmt{ .index = "idx_users_email" };

    try std.testing.expectEqualStrings("idx_users_email", stmt.index);
}

test "ReindexStmt table variant" {
    const stmt = ReindexStmt{ .table = "users" };

    try std.testing.expectEqualStrings("users", stmt.table);
}

test "ReindexStmt database variant" {
    const stmt = ReindexStmt{ .database = {} };

    try std.testing.expect(stmt == .database);
}

test "SetStmt basic structure" {
    const stmt = SetStmt{
        .parameter = "work_mem",
        .value = "4MB",
    };

    try std.testing.expectEqualStrings("work_mem", stmt.parameter);
    try std.testing.expectEqualStrings("4MB", stmt.value.?);
}

test "ShowStmt single parameter" {
    const stmt = ShowStmt{
        .parameter = "work_mem",
    };

    try std.testing.expectEqualStrings("work_mem", stmt.parameter.?);
}

test "ShowStmt SHOW ALL" {
    const stmt = ShowStmt{
        .parameter = null,
    };

    try std.testing.expect(stmt.parameter == null);
}

test "ResetStmt single parameter" {
    const stmt = ResetStmt{
        .parameter = "work_mem",
    };

    try std.testing.expectEqualStrings("work_mem", stmt.parameter.?);
}

test "ResetStmt RESET ALL" {
    const stmt = ResetStmt{
        .parameter = null,
    };

    try std.testing.expect(stmt.parameter == null);
}

test "Stmt union set" {
    const stmt = Stmt{
        .set = .{
            .parameter = "search_path",
            .value = "public",
        },
    };

    switch (stmt) {
        .set => |s| {
            try std.testing.expectEqualStrings("search_path", s.parameter);
            try std.testing.expectEqualStrings("public", s.value.?);
        },
        else => unreachable,
    }
}

test "Stmt union show" {
    const stmt = Stmt{
        .show = .{
            .parameter = "max_connections",
        },
    };

    switch (stmt) {
        .show => |s| {
            try std.testing.expectEqualStrings("max_connections", s.parameter.?);
        },
        else => unreachable,
    }
}

test "Stmt union reset" {
    const stmt = Stmt{
        .reset = .{
            .parameter = "statement_timeout",
        },
    };

    switch (stmt) {
        .reset => |s| {
            try std.testing.expectEqualStrings("statement_timeout", s.parameter.?);
        },
        else => unreachable,
    }
}
