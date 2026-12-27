# Silica Architecture Guide

> **Much of this page is a plan.** It was written before the features were there, and names programs,
> settings and functions that do not exist. [Getting Started](GETTING_STARTED.md) has what works today,
> and [the README](../README.md#what-is-not-there) what does not.

**Internal design, module structure, and implementation details**

> **Version**: v0.12 (Phase 12: Production Readiness)
> **Last Updated**: 2026-03-25

---

## Table of Contents

1. [Overview](#overview)
2. [System Architecture](#system-architecture)
3. [Storage Layer](#storage-layer)
4. [SQL Frontend](#sql-frontend)
5. [Query Engine](#query-engine)
6. [Transaction Manager](#transaction-manager)
7. [Concurrency Control](#concurrency-control)
8. [Replication](#replication)
9. [Module Dependency Graph](#module-dependency-graph)
10. [Key Algorithms](#key-algorithms)

---

## Overview

### Design Philosophy

Silica is a **production-grade relational database** written in Zig, inspired by SQLite's simplicity and PostgreSQL's feature completeness. The design follows these principles:

1. **Correctness first**: ACID guarantees, data integrity, crash recovery
2. **Simplicity**: Single-file format, minimal configuration, zero dependencies
3. **Performance**: B+Tree indexing, cost-based optimization, MVCC
4. **Embeddability**: In-process library with clean Zig API and C FFI
5. **Wire compatibility**: PostgreSQL protocol v3 for client library interop

### High-Level Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        Client Layer                          │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────┐    │
│  │  Zig API     │  │   C FFI      │  │ Wire Protocol   │    │
│  │ (Database)   │  │ (silica_*()) │  │ (PostgreSQL v3) │    │
│  └──────────────┘  └──────────────┘  └─────────────────┘    │
└──────────────────────────────────────────────────────────────┘
                            │
┌──────────────────────────────────────────────────────────────┐
│                      SQL Frontend                            │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────┐    │
│  │  Tokenizer   │→ │   Parser     │→ │   Analyzer      │    │
│  │  (Lexer)     │  │   (AST)      │  │   (Semantic)    │    │
│  └──────────────┘  └──────────────┘  └─────────────────┘    │
└──────────────────────────────────────────────────────────────┘
                            │
┌──────────────────────────────────────────────────────────────┐
│                      Query Engine                            │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────┐    │
│  │   Planner    │→ │  Optimizer   │→ │   Executor      │    │
│  │ (Logical)    │  │ (Physical)   │  │ (Volcano Model) │    │
│  └──────────────┘  └──────────────┘  └─────────────────┘    │
└──────────────────────────────────────────────────────────────┘
                            │
┌──────────────────────────────────────────────────────────────┐
│                   Transaction Manager                        │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────┐    │
│  │ Transactions │  │  Lock Mgr    │  │   Row Headers   │    │
│  │ (Savepoints) │  │ (FOR UPDATE) │  │  (Statements)   │    │
│  └──────────────┘  └──────────────┘  └─────────────────┘    │
└──────────────────────────────────────────────────────────────┘
                            │
┌──────────────────────────────────────────────────────────────┐
│                      Storage Layer                           │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────┐    │
│  │  B+Tree      │  │    Pages     │  │ Store of strata │    │
│  │ (Index)      │  │  (Sessions)  │  │ (Cache and Log) │    │
│  └──────────────┘  └──────────────┘  └─────────────────┘    │
└──────────────────────────────────────────────────────────────┘
                            │
┌──────────────────────────────────────────────────────────────┐
│                         OS Layer                             │
│         File I/O, fsync, mmap (optional), threads            │
└──────────────────────────────────────────────────────────────┘
```

---

## System Architecture

### File Format

A database is one file of pages. The pages, their checksums, the list of free ones and the log belong to a
store of [strata](https://github.com/yusa-imit/strata), a library of its own:

| Page | What is in it |
|---|---|
| 0 and 1 | strata's: page size, number of pages, first free page, how far the log has been copied |
| 2 | `SilicaDB`, the version of the format (3), the next transaction ID (`src/storage/file_info.zig`) |
| 3 | The root of the tree with the schema |
| from 4 on | Trees of tables and indexes, long values, free pages |

While a database is open, and after a crash, the directory `mydb.db-wal` with the files of the log is next
to it. The last session that closes the database copies the log to the file and deletes the directory.

Files of v1.0.x start with `SLCA` and have pages and a log of another format. The first `open` builds a new
file beside the old one, `mydb.db-upgrade`, and gives it the name when it is complete and on the disk. The
old file stays as `mydb.db-v1` (`src/sql/upgrade.zig`).

### Page Types

After the bytes of strata, a page from 3 on starts with a header of Silica (`src/storage/page.zig`): the
type of the page (an inner node or a leaf of a tree, or a part of a long value), how many cells it has, and
where its free space begins.

### Isolation & Durability

Silica provides **ACID guarantees** through:

- **Atomicity**: a commit is one record in the log. It is there as a whole or not at all, with changes of
  the schema too
- **Consistency**: Foreign keys, constraints, triggers enforce invariants
- **Isolation**: readers have a snapshot of all pages, and one transaction at a time changes something
- **Durability**: a commit waits until the log is on the disk. The pages are copied to the file later

---

## Storage Layer

### Pages

**Purpose**: How a session reads, changes, adds and frees pages, and commits that or takes it back.

**Location**: `src/storage/pages.zig`, on a store of strata that `src/storage/storage.zig` opens

- `Pages.view` holds a page for reading. Its bytes stay the same until `release`.
- `Pages.edit` holds a page for changing it, `create` adds one, and `free` gives one back.
- `begin`, `commit` and `rollback` are a transaction, and `savepoint` and `rollbackTo` a part of one.
- `newestLease` is a snapshot of the last commit. The statements of a session outside its transaction read
  from one each, and so do the rows of a result while they are read.

A transaction never writes over what others read: a changed page is a new version of it, in memory or, if
there are more than `cache_size` of them, in the log. So no reader waits for a writer, and a rollback only
forgets the new versions.

**Storage** is one open file. All sessions of the process with `exclusive = false` share one, and so do those of `openSession`. Two sessions
that change something take turns, and one waits `lock_timeout_ms` for the other at most.

### B+Tree

**Purpose**: Index structure for fast key-value lookups, range scans, and sorted access.

**Location**: `src/storage/btree.zig` (4300 lines)

**Key operations:**

```zig
pub const BTree = struct {
    pager: *Pager,
    buffer_pool: *BufferPool,
    root_page: u64,

    pub fn insert(self: *BTree, key: []const u8, value: []const u8) !void;
    pub fn delete(self: *BTree, key: []const u8) !void;
    pub fn lookup(self: *BTree, key: []const u8) !?[]const u8;
    pub fn scan(self: *BTree, start_key: ?[]const u8) !Cursor;
    pub fn split(self: *BTree, node_page: u64) !void;
    pub fn merge(self: *BTree, node_page: u64) !void;
};

pub const Cursor = struct {
    btree: *BTree,
    page_num: u64,
    cell_idx: u16,

    pub fn next(self: *Cursor) !?KVPair;
    pub fn prev(self: *Cursor) !?KVPair;
};
```

**Internal node layout:**

```
Internal Node (page_type = .internal):
┌────────────────────────────────────────┐
│ PageHeader (8 bytes)                   │
│   page_type: .internal                 │
│   cell_count: N                        │
├────────────────────────────────────────┤
│ Cell Offset Array [N * 2 bytes]        │
│   [offset_0, offset_1, ..., offset_N-1]│
├────────────────────────────────────────┤
│ Right Child Pointer (8 bytes)          │
│   Page number of rightmost child       │
├────────────────────────────────────────┤
│ Free Space                             │
├────────────────────────────────────────┤
│ Cell Area (grows upward from bottom)   │
│ ┌──────────────────────────────────┐   │
│ │ Cell 0:                          │   │
│ │   Key Length (varint)            │   │
│ │   Key Data                       │   │
│ │   Child Page Number (8 bytes)    │   │
│ └──────────────────────────────────┘   │
│ ┌──────────────────────────────────┐   │
│ │ Cell 1: ...                      │   │
│ └──────────────────────────────────┘   │
└────────────────────────────────────────┘
```

**Leaf node layout:**

```
Leaf Node (page_type = .leaf):
┌────────────────────────────────────────┐
│ PageHeader (8 bytes)                   │
│   page_type: .leaf                     │
│   cell_count: N                        │
├────────────────────────────────────────┤
│ Cell Offset Array [N * 2 bytes]        │
├────────────────────────────────────────┤
│ Next Leaf Pointer (8 bytes)            │
│   Page number of next leaf (for scans) │
├────────────────────────────────────────┤
│ Free Space                             │
├────────────────────────────────────────┤
│ Cell Area                              │
│ ┌──────────────────────────────────┐   │
│ │ Cell 0:                          │   │
│ │   Key Length (varint)            │   │
│ │   Key Data                       │   │
│ │   Value Length (varint)          │   │
│ │   Value Data (or overflow ptr)   │   │
│ └──────────────────────────────────┘   │
└────────────────────────────────────────┘
```

**Split algorithm:**

When a leaf node exceeds `page_size` during insert:
1. Allocate a new sibling page
2. Move top half of cells to sibling
3. Update parent's cell array to include new separator key
4. If parent overflows, recursively split parent
5. If root splits, create new root (tree height increases)

**Merge algorithm:**

When a leaf node falls below fill threshold (< 50%) during delete:
1. Check left/right siblings for merge candidate
2. If combined size fits in one page, merge:
   - Move all cells from sibling to current node
   - Free sibling page
   - Remove separator key from parent
3. If parent underflows, recursively merge parent

**Range scan:**

To scan `WHERE key >= 'start' AND key < 'end'`:
1. Search for `start` key (descend to leaf)
2. Iterate cells in leaf, returning matching keys
3. Follow `next_leaf` pointer to continue scan
4. Stop when `key >= end` or end of table

---

## SQL Frontend

### Tokenizer

**Purpose**: Lexical analysis — convert SQL text into token stream.

**Location**: `src/sql/tokenizer.zig` (1100 lines)

**Token types:**

```zig
pub const TokenType = enum {
    // Keywords
    select, insert, update, delete, create, alter, drop,
    table, index, view, trigger, function,
    where, from, join, on, group_by, having, order_by, limit,
    and_, or_, not_,

    // Literals
    integer_literal,   // 42
    float_literal,     // 3.14
    string_literal,    // 'hello'
    identifier,        // column_name

    // Operators
    equals,            // =
    not_equals,        // !=, <>
    less_than,         // <
    greater_than,      // >
    plus, minus, star, slash,

    // Punctuation
    lparen, rparen, comma, semicolon, dot,

    // Special
    eof,
    invalid,
};

pub const Token = struct {
    type: TokenType,
    lexeme: []const u8,  // Source text slice
    line: u32,
    column: u32,
};
```

**Key operations:**

```zig
pub const Tokenizer = struct {
    input: []const u8,
    position: usize,
    line: u32,
    column: u32,

    pub fn init(input: []const u8) Tokenizer;
    pub fn next(self: *Tokenizer) Token;
    pub fn peek(self: *Tokenizer) Token;
    pub fn expect(self: *Tokenizer, expected: TokenType) !Token;
};
```

**String literal handling:**

Single-quoted strings with escape sequences:
- `''` → `'` (doubled quote = literal quote)
- `\n` → newline
- `\t` → tab

**Identifier case sensitivity:**

Unquoted identifiers are **case-insensitive** (lowercased):
- `SELECT UserId` → tokens: `select`, `userid`

Double-quoted identifiers are **case-sensitive**:
- `SELECT "UserId"` → tokens: `select`, `UserId`

### Parser

**Purpose**: Syntax analysis — convert token stream into Abstract Syntax Tree (AST).

**Location**: `src/sql/parser.zig` (3500 lines), `src/sql/ast.zig` (800 lines)

**Parsing technique**: Recursive Descent (top-down, LL(1))

**AST node hierarchy:**

```zig
pub const Stmt = union(enum) {
    select: SelectStmt,
    insert: InsertStmt,
    update: UpdateStmt,
    delete: DeleteStmt,
    create_table: CreateTableStmt,
    create_index: CreateIndexStmt,
    drop_table: DropTableStmt,
    // ... 30+ statement types
};

pub const SelectStmt = struct {
    columns: []SelectColumn,
    from: ?TableRef,
    where_clause: ?Expr,
    group_by: ?[]Expr,
    having: ?Expr,
    order_by: ?[]OrderByExpr,
    limit: ?LimitExpr,
    // ... window functions, CTEs, etc.
};

pub const Expr = union(enum) {
    column_ref: ColumnRef,
    literal: Literal,
    binary_op: BinaryOp,
    function_call: FunctionCall,
    subquery: SelectStmt,
    case_expr: CaseExpr,
    bind_parameter: u32,  // Prepared statement placeholder
    // ... 20+ expression types
};
```

**Errors:**

The parser stops at the first mistake. It names the token there and what it expected instead, and the
shell and the clients of the server show the place. The names in the AST are parts of the text of the
statement, so the later steps can tell the place of a name too (`src/sql/failure.zig`).

**Example parse:**

```sql
SELECT name, age FROM users WHERE age > 25 ORDER BY name LIMIT 10;
```

Parsed AST:
```
SelectStmt {
  columns: [
    { expr: ColumnRef("name"), alias: null },
    { expr: ColumnRef("age"), alias: null },
  ],
  from: TableRef("users", alias: null),
  where_clause: BinaryOp {
    op: GreaterThan,
    left: ColumnRef("age"),
    right: IntegerLiteral(25),
  },
  order_by: [
    { expr: ColumnRef("name"), direction: Ascending },
  ],
  limit: LimitExpr { count: 10, offset: null },
}
```

### Semantic Analyzer

**Purpose**: Type checking, name resolution, constraint validation.

**Location**: `src/sql/analyzer.zig` (4100 lines)

**Key operations:**

```zig
pub const Analyzer = struct {
    schema: *SchemaProvider,
    allocator: Allocator,

    pub fn analyzeStmt(self: *Analyzer, stmt: ast.Stmt) !AnalyzedStmt;
    pub fn resolveColumn(self: *Analyzer, col_ref: ast.ColumnRef) !ResolvedColumn;
    pub fn inferType(self: *Analyzer, expr: ast.Expr) !ColumnType;
    pub fn checkConstraints(self: *Analyzer, stmt: ast.Stmt) !void;
};

pub const ResolvedColumn = struct {
    table: []const u8,
    column: []const u8,
    col_type: ColumnType,
    nullable: bool,
};
```

**Analysis phases:**

1. **Name resolution**: Map column references to schema definitions
   - Handle table aliases (`SELECT u.name FROM users u`)
   - Resolve ambiguous columns (error if not qualified)
   - Expand `SELECT *` to column list

2. **Type inference**: Compute result types for expressions
   - Literal types: `42` → INTEGER, `'hello'` → TEXT
   - Binary ops: `age + 5` → INTEGER (if `age` is INTEGER)
   - Function calls: `LENGTH('hello')` → INTEGER
   - Coercion: `age = '25'` → implicit cast to INTEGER

3. **Constraint validation**:
   - Primary key uniqueness (during INSERT/UPDATE)
   - Foreign key references (table + column existence)
   - NOT NULL enforcement
   - CHECK constraints

4. **Permission checks** (future):
   - Table access (SELECT/INSERT/UPDATE/DELETE)
   - Column access (for row-level security)

---

## Query Engine

### Planner

**Purpose**: Convert analyzed AST into logical query plan.

**Location**: `src/sql/planner.zig` (1800 lines)

**Logical plan nodes:**

```zig
pub const LogicalPlan = struct {
    root: *Node,
    plan_type: PlanType,  // .select, .insert, .update, .delete
};

pub const Node = union(enum) {
    scan: ScanNode,
    filter: FilterNode,
    project: ProjectNode,
    join: JoinNode,
    sort: SortNode,
    limit: LimitNode,
    aggregate: AggregateNode,
    // ... 15+ node types
};

pub const ScanNode = struct {
    table: []const u8,
    columns: []ResolvedColumn,
    index: ?[]const u8,  // NULL = seq scan, else index scan
};

pub const JoinNode = struct {
    left: *Node,
    right: *Node,
    join_type: JoinType,  // .inner, .left, .right, .full
    condition: Expr,
};
```

**Planning process:**

1. **FROM clause**: Create scan nodes for each table
2. **JOIN clause**: Create join nodes (Cartesian product if no condition)
3. **WHERE clause**: Create filter nodes
4. **GROUP BY**: Create aggregate nodes
5. **SELECT clause**: Create project nodes (column selection)
6. **ORDER BY**: Create sort nodes
7. **LIMIT/OFFSET**: Create limit nodes

**Example plan:**

```sql
SELECT name, COUNT(*) FROM users WHERE age > 25 GROUP BY name ORDER BY COUNT(*) DESC LIMIT 10;
```

Logical plan:
```
Limit (10)
  └─ Sort (COUNT(*) DESC)
      └─ Aggregate (GROUP BY name, COUNT(*))
          └─ Filter (age > 25)
              └─ Scan (users)
```

### Optimizer

**Purpose**: Transform logical plan into efficient physical plan.

**Location**: `src/sql/optimizer.zig` (1500 lines)

**Optimization rules:**

1. **Predicate pushdown**: Move filters closer to scans
   ```
   Before: Join → Filter (users.age > 25)
   After:  Join → Scan(users, filter: age > 25)
   ```

2. **Index selection**: Replace sequential scan with index scan
   ```
   Before: Scan(users, filter: id = 42)
   After:  IndexScan(users, index: PRIMARY KEY, key: 42)
   ```

3. **Join reordering**: Optimize multi-table joins (cost-based)
   ```
   Before: users JOIN orders JOIN items
   After:  items JOIN orders JOIN users  (if items.rows < users.rows)
   ```

4. **Projection elimination**: Remove unused columns early
   ```
   Before: Scan(users, columns: [id, name, email, age]) → Project(name)
   After:  Scan(users, columns: [name])
   ```

5. **Constant folding**: Evaluate compile-time expressions
   ```
   Before: WHERE age > (20 + 5)
   After:  WHERE age > 25
   ```

**Cost model:**

```zig
pub const CostEstimator = struct {
    pub fn estimateSeqScan(rows: u64) f64 {
        return @as(f64, @floatFromInt(rows)) * SEQ_SCAN_COST_PER_ROW;
    }

    pub fn estimateIndexScan(rows: u64, selectivity: f64) f64 {
        const matched_rows = @as(f64, @floatFromInt(rows)) * selectivity;
        return matched_rows * INDEX_SCAN_COST_PER_ROW + INDEX_LOOKUP_COST;
    }

    pub fn estimateJoin(left_rows: u64, right_rows: u64, join_type: JoinType) f64 {
        return switch (join_type) {
            .nested_loop => @as(f64, @floatFromInt(left_rows * right_rows)),
            .hash => @as(f64, @floatFromInt(left_rows + right_rows)) * HASH_BUILD_COST,
        };
    }
};
```

**Statistics-based estimation:**

After `ANALYZE` command, optimizer uses:
- Table row counts
- Column histograms (equi-depth, ~10 buckets)
- Index statistics (unique values, NULL count)

### Executor

**Purpose**: Execute physical plan and return result rows.

**Location**: `src/sql/executor.zig` (7000 lines)

**Execution model**: Volcano (iterator-based, pull model)

Each operator implements the iterator interface:

```zig
pub const Operator = struct {
    vtable: *const VTable,
    state: *anyopaque,  // Operator-specific state

    pub const VTable = struct {
        open: *const fn (*anyopaque) anyerror!void,
        next: *const fn (*anyopaque) anyerror!?Row,
        close: *const fn (*anyopaque) void,
    };

    pub fn open(self: *Operator) !void {
        return self.vtable.open(self.state);
    }

    pub fn next(self: *Operator) !?Row {
        return self.vtable.next(self.state);
    }

    pub fn close(self: *Operator) void {
        self.vtable.close(self.state);
    }
};
```

**Example operators:**

**SeqScanOp:**

```zig
pub const SeqScanOp = struct {
    table_name: []const u8,
    cursor: ?BTree.Cursor,
    filter: ?Expr,

    pub fn open(self: *SeqScanOp) !void {
        self.cursor = try btree.scan(null);  // Start from first key
    }

    pub fn next(self: *SeqScanOp) !?Row {
        while (try self.cursor.?.next()) |kv| {
            const row = try deserializeRow(kv.value);
            if (self.filter == null or try evaluateExpr(self.filter.?, row)) {
                return row;
            }
        }
        return null;  // End of scan
    }

    pub fn close(self: *SeqScanOp) void {
        self.cursor = null;
    }
};
```

**NestedLoopJoinOp:**

```zig
pub const NestedLoopJoinOp = struct {
    left: *Operator,
    right: *Operator,
    condition: Expr,
    current_left_row: ?Row,

    pub fn open(self: *NestedLoopJoinOp) !void {
        try self.left.open();
        try self.right.open();
        self.current_left_row = try self.left.next();
    }

    pub fn next(self: *NestedLoopJoinOp) !?Row {
        while (self.current_left_row != null) {
            while (try self.right.next()) |right_row| {
                const joined_row = try combineRows(self.current_left_row.?, right_row);
                if (try evaluateExpr(self.condition, joined_row)) {
                    return joined_row;
                }
            }
            // Right input exhausted, fetch next left row and reset right
            self.current_left_row = try self.left.next();
            self.right.close();
            try self.right.open();
        }
        return null;  // Both inputs exhausted
    }

    pub fn close(self: *NestedLoopJoinOp) void {
        self.left.close();
        self.right.close();
    }
};
```

---

## Transaction Manager

### Transactions

**Location**: `src/sql/engine.zig` (`TransactionContext`, `Scope`), `src/sql/stored_row.zig`

1. **BEGIN** changes nothing. Under READ COMMITTED each statement reads the last commit. Under REPEATABLE
   READ and SERIALIZABLE, the first statement takes a snapshot for all of them.
2. **The first change** waits until no other session has a transaction, and gets a transaction ID. If the
   snapshot is not the last commit any more, it fails with `SerializationFailure`.
3. **Each statement** that changes something has a savepoint of its own, so one that fails is taken back
   alone. A row has the ID of its transaction and the number of its statement, so that a statement does not
   see the rows that it adds.
4. **COMMIT** writes the changed pages to the log as one record and waits for the disk.
5. **A commit that finds `write_back_pages` pages in the log** copies them to the file, as they are at the
   last commit or, if somebody still reads an older one, at that one.

A deleted row is gone from the tree at once: whoever still reads it has a snapshot with the old page. That
is why nothing is left for VACUUM to clean up. DROP, TRUNCATE, REINDEX and an ALTER TABLE that writes the rows
anew free all pages of the old trees (`Catalog.replaceTable` and `Catalog.dropTable`).

**After a crash**, `open` reads the log up to the last record that is complete, and goes on from there.

### Lock Manager

**Purpose**: The rows that SELECT ... FOR UPDATE and FOR SHARE have read in a transaction, for `pg_locks`.
Nobody waits for these locks: only one session at a time can change something, and these statements wait
for that turn like an UPDATE. So there is no deadlock either. The rest of the module has no user.

**Location**: `src/tx/lock.zig` (800 lines)

**Lock types:**

```zig
pub const LockMode = enum {
    // Table locks (coarse-grained)
    access_share,        // SELECT
    row_share,           // SELECT FOR UPDATE
    row_exclusive,       // INSERT/UPDATE/DELETE
    share_update_exclusive,  // VACUUM, ANALYZE
    share,               // CREATE INDEX
    share_row_exclusive, // (rare)
    exclusive,           // (rare)
    access_exclusive,    // DROP TABLE, VACUUM FULL

    // Row locks (fine-grained)
    row_share_lock,      // SELECT FOR SHARE
    row_exclusive_lock,  // SELECT FOR UPDATE, UPDATE, DELETE
};
```

**Lock compatibility matrix:**

|                      | AccessShare | RowShare | RowExclusive | ShareUpdateExclusive | Share | ShareRowExclusive | Exclusive | AccessExclusive |
|----------------------|-------------|----------|--------------|----------------------|-------|-------------------|-----------|-----------------|
| **AccessShare**      | ✓           | ✓        | ✓            | ✓                    | ✓     | ✓                 | ✗         | ✗               |
| **RowShare**         | ✓           | ✓        | ✓            | ✓                    | ✓     | ✗                 | ✗         | ✗               |
| **RowExclusive**     | ✓           | ✓        | ✓            | ✗                    | ✗     | ✗                 | ✗         | ✗               |
| **ShareUpdateExclusive** | ✓       | ✓        | ✗            | ✗                    | ✗     | ✗                 | ✗         | ✗               |
| **Share**            | ✓           | ✓        | ✗            | ✗                    | ✓     | ✗                 | ✗         | ✗               |
| **ShareRowExclusive**| ✓           | ✗        | ✗            | ✗                    | ✗     | ✗                 | ✗         | ✗               |
| **Exclusive**        | ✗           | ✗        | ✗            | ✗                    | ✗     | ✗                 | ✗         | ✗               |
| **AccessExclusive**  | ✗           | ✗        | ✗            | ✗                    | ✗     | ✗                 | ✗         | ✗               |

**Lock data structures:**

```zig
pub const LockManager = struct {
    table_locks: HashMap(TableID, TableLockList),
    row_locks: HashMap(RowID, RowLockList),
    wait_graph: WaitGraph,  // For deadlock detection

    pub fn acquireTableLock(self: *LockManager, txn_id: u64, table_id: u64, mode: LockMode) !void;
    pub fn acquireRowLock(self: *LockManager, txn_id: u64, row_id: u64, mode: LockMode) !void;
    pub fn releaseAllLocks(self: *LockManager, txn_id: u64) void;
    pub fn detectDeadlock(self: *LockManager) !?[]u64;  // Returns cycle of txn IDs
};

pub const TableLockList = struct {
    holders: ArrayList(LockHolder),  // Transactions currently holding lock
    waiters: ArrayList(LockWaiter),  // Transactions waiting for lock
};

pub const LockHolder = struct {
    txn_id: u64,
    mode: LockMode,
    count: u32,  // Lock count (for lock upgrades)
};
```

**Deadlock detection:**

Silica uses a **wait-for graph** to detect deadlocks:

1. Build graph: `Txn A → Txn B` if A waits for lock held by B
2. Run DFS to detect cycles
3. If cycle found, abort youngest transaction (smallest txn_id)

**Lock upgrade:**

If a transaction holds a lock and requests a stronger lock:
- `RowShareLock` → `RowExclusiveLock`: Allowed (no waiting txns)
- Upgrade fails if other transactions hold conflicting locks

---

## Concurrency Control

### Isolation

Old versions of pages, and not of rows, are what lets a reader go on while others change the table
(see [Pages](#pages)). `src/tx/mvcc.zig` has versions of rows, which only files of v1.0.x still need.

| Level | What a transaction sees | A change of rows that others have changed meanwhile |
|-------|-----------------|---------------------|
| **READ COMMITTED**, the default | Each statement sees the last commit before it | goes on with the new rows |
| **REPEATABLE READ** | One commit from the first statement on | `SerializationFailure` |
| **SERIALIZABLE** | The same | `SerializationFailure` |

READ UNCOMMITTED is READ COMMITTED, as in PostgreSQL.

A transaction that changes something is the only one that does. In REPEATABLE READ and SERIALIZABLE, it also
has to have the last commit as its snapshot. So such transactions are as if they had run one after another,
and write skew cannot happen:

```sql
-- At least one doctor has to be on call. Both transactions see two of them.
-- T1
BEGIN ISOLATION LEVEL SERIALIZABLE;
SELECT count(*) FROM doctors WHERE on_call;
-- T2 does the same with doctor 2, and commits first
UPDATE doctors SET on_call = FALSE WHERE id = 1;  -- SerializationFailure: run T1 again
```

---

## Replication

Servers of a group have the same database, see [Three Servers](THREE_SERVERS.md) for how to use them.
`src/server/group.zig` does it, with two packages: [synod](https://github.com/yusa-imit/synod) for the log that the
servers agree on (Raft), and [strata](https://github.com/yusa-imit/strata) for the files of that log and for the
database.

**What goes into the log** is what a transaction has changed in the pages, not its statements. So a function
such as `now()` or `random()` has one value on all servers, and a server that gets a change does not run any
SQL. `Transaction.write_changes` of strata makes such a record, and `apply_changes` does the same to the
pages of another server.

**A commit** on the server that leads:

```
session                    Group.commit              synod                    the others
  │ COMMIT                      │                      │                         │
  ├────────────────────────────>│ write_changes        │                         │
  │                             ├─────────────────────>│ append ────────────────>│ write, sync
  │  (its transaction           │                      │ write, sync             │
  │   is still open)            │                      │<────────────────────────┤
  │                             │        apply         │ most of them have it    │
  │                             │<─────────────────────┤ ───────────────────────>│ apply_changes,
  │                             │ commit the store     │                         │ commit the store
  │<────────────────────────────┤                      │                         │
```

A store has one transaction at a time, so there is one commit on its way at a time too. If another server
comes to lead and has something else at that place in the log, the transaction is rolled back and the client
gets 40001. If nobody here can know, it gets 08007.

**The place in the log** is in the store, in a note of 32 bytes that a commit writes together with its pages.
So a commit of the store need not wait for its disk: after a power cut, the server finds the note of an older
commit, and applies the rest of the log again. The store waits for its disk before the log is cut off.

**A snapshot** is a copy of the database at some moment. A server that was away for longer than the log goes
back gets one, and `Transaction.replace_all` makes it the database, while sessions go on reading the old one.

**Reads** on the leader ask the others first whether it still leads (`Quorum.awaitNewest`). One question
stands for all sessions that wait at that moment. Reads on another server ask nobody.

**The list of servers** is on a page of the database (`src/server/servers.zig`), so it is a commit like any
other, and a part of each snapshot.

`tests/group` stops the servers of a group in several ways while clients count, move money and change tables,
and compares what they were told with what is there. One of the tests runs a server on a model of a disk
that forgets what was not synced.

The code in `src/replication` is older. Nothing uses it.

---

## Module Dependency Graph

```
┌──────────────────────────────────────────────────────────────┐
│                          main.zig                            │
│                       (Entry Point)                          │
└─────────────────────┬────────────────────────────────────────┘
                      │
         ┌────────────┴─────────────┬────────────────┐
         │                          │                │
         ▼                          ▼                ▼
    ┌─────────┐              ┌──────────┐      ┌─────────┐
    │ cli.zig │              │ tui.zig  │      │ server/ │
    │ (CLI)   │              │  (TUI)   │      │(Server) │
    └────┬────┘              └─────┬────┘      └────┬────┘
         │                         │                │
         └─────────────┬───────────┴────────────────┘
                       │
                       ▼
              ┌────────────────┐
              │ sql/engine.zig │
              │  (Database)    │
              └────────┬───────┘
                       │
         ┌─────────────┼─────────────┐
         │             │             │
         ▼             ▼             ▼
    ┌────────┐   ┌──────────┐  ┌─────────┐
    │ sql/   │   │   tx/    │  │catalog/ │
    │executor│   │ (WAL,    │  │(Schema) │
    │        │   │  MVCC,   │  │         │
    │        │   │  Lock)   │  │         │
    └────┬───┘   └─────┬────┘  └────┬────┘
         │             │            │
         └──────┬──────┴────────────┘
                │
                ▼
         ┌──────────────┐
         │  storage/    │
         │  (B+Tree,    │
         │   Buffer,    │
         │   Page)      │
         └──────┬───────┘
                │
                ▼
         ┌──────────────┐
         │    util/     │
         │  (CRC32C,    │
         │   Varint)    │
         └──────────────┘
```

**Build order (bottom-up):**

1. `util/` — Pure functions, no dependencies
2. `storage/` — Depends on `util/`
3. `catalog/` — Depends on `storage/`
4. `tx/` — Depends on `storage/`, `catalog/`
5. `sql/` (tokenizer, parser, analyzer) — Depends on `catalog/`
6. `sql/` (planner, optimizer, executor) — Depends on `tx/`, `storage/`, `catalog/`
7. `sql/engine.zig` — Depends on all `sql/` and `tx/`
8. `server/` — Depends on `sql/engine.zig`
9. `cli.zig`, `tui.zig` — Depends on `sql/engine.zig`
10. `main.zig` — Entry point

---

## Key Algorithms

### B+Tree Bulk Loading

**Purpose**: Fast initial load of sorted data (10-100x faster than sequential inserts).

**Algorithm:**

1. Sort input data by key
2. Build leaf nodes bottom-up (fill to ~90% capacity)
3. Build internal nodes from leaf separator keys
4. Set `next_leaf` pointers for range scans

**Pseudocode:**

```
bulkLoad(sorted_kvs):
  leaves = []
  current_leaf = allocPage()

  for kv in sorted_kvs:
    if current_leaf.isFull():
      leaves.append(current_leaf)
      current_leaf = allocPage()
    current_leaf.append(kv)

  leaves.append(current_leaf)

  # Link leaves
  for i in 0..leaves.len-1:
    leaves[i].next_leaf = leaves[i+1].page_num

  # Build internal nodes
  return buildInternal(leaves)

buildInternal(nodes):
  if nodes.len == 1:
    return nodes[0]  # Root

  parents = []
  current_parent = allocPage()

  for node in nodes:
    separator_key = node.firstKey()
    if current_parent.isFull():
      parents.append(current_parent)
      current_parent = allocPage()
    current_parent.append(separator_key, node.page_num)

  parents.append(current_parent)
  return buildInternal(parents)  # Recurse
```

### Histogram-Based Selectivity Estimation

**Purpose**: Estimate how many rows match a predicate (for cost-based optimization).

**Data structure:**

```zig
pub const Histogram = struct {
    buckets: []Bucket,  // Equi-depth buckets (~10 buckets)

    pub const Bucket = struct {
        min_value: Value,
        max_value: Value,
        distinct_count: u64,
        row_count: u64,
    };
};
```

**Estimation:**

```zig
pub fn estimateSelectivity(hist: Histogram, predicate: Predicate) f64 {
    switch (predicate) {
        .equals => |val| {
            const bucket = hist.findBucket(val);
            return 1.0 / @as(f64, @floatFromInt(bucket.distinct_count));
        },
        .range => |range| {
            var total_rows: u64 = 0;
            for (hist.buckets) |bucket| {
                if (bucket.overlaps(range)) {
                    total_rows += bucket.row_count * bucket.overlapRatio(range);
                }
            }
            return @as(f64, @floatFromInt(total_rows)) / @as(f64, @floatFromInt(hist.totalRows()));
        },
    }
}
```

**Example:**

```sql
SELECT * FROM users WHERE age BETWEEN 25 AND 35;
```

Histogram:
```
Bucket 0: [18, 24], 1000 rows, 7 distinct
Bucket 1: [25, 34], 1500 rows, 10 distinct
Bucket 2: [35, 44], 1200 rows, 10 distinct
```

Estimated selectivity:
- Bucket 1 fully overlaps → 1500 rows
- Bucket 2 partially overlaps (only 35) → 1200 * (1/10) = 120 rows
- **Total**: 1620 / 3700 = 0.437 (43.7% of rows match)

### Deadlock Detection (DFS Cycle Detection)

**Purpose**: Detect cycles in wait-for graph to identify deadlocks.

**Algorithm:**

```zig
pub fn detectDeadlock(wait_graph: WaitGraph) ?[]TxnID {
    var visited = HashSet(TxnID).init(allocator);
    var stack = ArrayList(TxnID).init(allocator);

    for (wait_graph.nodes) |txn_id| {
        if (dfs(wait_graph, txn_id, &visited, &stack)) {
            return stack.items;  // Cycle found
        }
    }

    return null;  // No cycle
}

fn dfs(graph: WaitGraph, node: TxnID, visited: *HashSet, stack: *ArrayList) bool {
    if (stack.contains(node)) {
        // Cycle detected: node is already in current path
        return true;
    }

    if (visited.contains(node)) {
        // Already visited in previous path, no cycle from here
        return false;
    }

    visited.put(node);
    stack.append(node);

    for (graph.outgoing(node)) |neighbor| {
        if (dfs(graph, neighbor, visited, stack)) {
            return true;
        }
    }

    _ = stack.pop();
    return false;
}
```

**Abort strategy:**

When a cycle is detected, abort the **youngest transaction** (highest txn_id) to minimize wasted work.

---

## Performance Characteristics

### Time Complexity

| Operation | Average | Worst Case | Notes |
|-----------|---------|------------|-------|
| B+Tree insert | O(log n) | O(log n) | With splits |
| B+Tree lookup | O(log n) | O(log n) | Binary search + tree traversal |
| B+Tree delete | O(log n) | O(log n) | With merges |
| B+Tree range scan | O(log n + k) | O(log n + k) | k = result size |
| Hash index lookup | O(1) | O(n) | Worst case: all keys hash to same bucket |
| Sequential scan | O(n) | O(n) | Full table scan |
| Nested loop join | O(n × m) | O(n × m) | n, m = table sizes |
| Hash join | O(n + m) | O(n × m) | Worst case: hash collisions |
| Sort | O(n log n) | O(n log n) | External merge sort |

### Space Complexity

| Component | Memory Usage | Notes |
|-----------|--------------|-------|
| Buffer pool | `capacity × page_size` | Default: 2000 × 4096 = 8 MB |
| Transaction table | `O(active_txns)` | Typically < 1000 entries |
| Lock table | `O(locks)` | Grows with concurrent writes |
| Query arena | `O(plan_size)` | Freed after query execution |
| WAL buffer | `wal_buffers` | Default: 16 MB |

---

## Future Enhancements

### Planned Features

1. **Parallel query execution**: Intra-query parallelism for large scans/aggregates
2. **Adaptive indexing**: Automatic index creation based on query patterns
3. **Compression**: Page-level compression (LZ4, Zstd)
4. **Partitioning**: Range, hash, list partitioning
5. **Materialized views**: Incremental maintenance
6. **Query compilation**: JIT compilation for hot paths (LLVM backend)
7. **Distributed transactions**: 2PC for multi-database consistency

### Optimization Opportunities

- **Columnar storage**: For OLAP workloads (analytical queries)
- **Vectorized execution**: Process rows in batches (SIMD)
- **Index-only scans**: Avoid table access when index covers query
- **Join pruning**: Skip outer join sides when not needed
- **Predicate reordering**: Evaluate cheap filters first

---

## Appendix

### File Reference

| Module | Lines | Tests | Description |
|--------|-------|-------|-------------|
| `src/main.zig` | 250 | 0 | Entry point, CLI/TUI routing |
| `src/cli.zig` | 380 | 0 | CLI argument parsing |
| `src/tui.zig` | 1376 | 18 | TUI database browser |
| `src/storage/storage.zig` | 310 | 0 | Open files and their sessions |
| `src/storage/pages.zig` | 470 | 2 | How a session reads and changes pages |
| `src/storage/page.zig` | 1400 | 24 | Header of a page; reads files of v1.0.x |
| `src/storage/btree.zig` | 4300 | 53 | B+Tree index |
| `src/storage/buffer_pool.zig` | 2200 | 37 | Reads files of v1.0.x |
| `src/storage/overflow.zig` | 280 | 18 | Overflow page handling |
| `src/sql/tokenizer.zig` | 1100 | 142 | SQL lexer |
| `src/sql/parser.zig` | 3500 | 785 | SQL parser (AST) |
| `src/sql/analyzer.zig` | 4100 | 198 | Semantic analysis |
| `src/sql/planner.zig` | 1800 | 87 | Logical plan generation |
| `src/sql/optimizer.zig` | 1500 | 64 | Query optimization |
| `src/sql/executor.zig` | 7000 | 360 | Query execution |
| `src/sql/engine.zig` | 9000 | 515 | Database integration |
| `src/sql/stored_row.zig` | 120 | 2 | Which statement a row is from |
| `src/sql/upgrade.zig` | 500 | 5 | Makes a new file from one of v1.0.x |
| `src/tx/wal.zig` | 2900 | 53 | Reads the log of v1.0.x |
| `src/tx/mvcc.zig` | 3200 | 88 | Reads rows of v1.0.x |
| `src/tx/lock.zig` | 800 | 60 | Lock manager |
| `src/server/wire.zig` | 1900 | 58 | PostgreSQL wire protocol |
| `src/server/connection.zig` | 890 | 0 | Statements, portals and transactions of a client |
| `src/server/value.zig` | 480 | 4 | Values as text and binary, and their type OIDs |
| `src/sql/typing.zig` | 1030 | 2 | Types of columns and parameters before a statement runs |
| `src/util/checksum.zig` | 120 | 12 | CRC32C checksums |
| `src/util/varint.zig` | 150 | 19 | Variable-length integers |
| **Total** | **~40,000** | **2766** | 43 modules |

### Glossary

- **ACID**: Atomicity, Consistency, Isolation, Durability
- **AST**: Abstract Syntax Tree
- **B+Tree**: Self-balancing tree data structure for sorted data
- **CRC32C**: Cyclic Redundancy Check (Castagnoli polynomial)
- **CTE**: Common Table Expression (WITH clause)
- **DML**: Data Manipulation Language (SELECT, INSERT, UPDATE, DELETE)
- **DDL**: Data Definition Language (CREATE, ALTER, DROP)
- **LSN**: Log Sequence Number (WAL position)
- **LRU**: Least Recently Used (eviction policy)
- **MVCC**: Multi-Version Concurrency Control
- **PITR**: Point-In-Time Recovery
- **SSI**: Serializable Snapshot Isolation
- **TID**: Tuple Identifier (row ID)
- **WAL**: Write-Ahead Log

---

**Questions or Contributions?**

- GitHub: [github.com/yusa-imit/silica/issues](https://github.com/yusa-imit/silica/issues)
- Email: yusa@example.com

**Last Updated**: 2026-03-25
**Version**: v0.12 (Phase 12: Production Readiness)
