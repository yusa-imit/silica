# Silica Examples

This directory contains example SQL scripts and code samples demonstrating Silica's features.

## SQL Examples

### `quickstart.sql` — Minimal Quick Start

A minimal working example to get started quickly:
- Basic table creation
- Simple INSERT queries
- SELECT with WHERE and ORDER BY
- Perfect for first-time users

**Run:**
```bash
silica quickstart.db < quickstart.sql
```

### `tutorial_simple.sql` — Core SQL Operations

Covers essential SQL operations without complex joins:
- Table creation with constraints
- INSERT, UPDATE, DELETE
- SELECT queries with filtering and sorting
- Aggregate functions
- Transactions
- Basic indexes

**Run:**
```bash
silica tutorial_simple.db < tutorial_simple.sql
```

### `tutorial.sql` — Comprehensive SQL Tutorial

A complete SQL tutorial covering:
- Table creation with constraints (PRIMARY KEY, FOREIGN KEY, CHECK, UNIQUE)
- Data types (INTEGER, TEXT, BOOLEAN, TIMESTAMP)
- INSERT operations (single and multi-row)
- Basic queries (SELECT, WHERE, ORDER BY)
- Joins (INNER JOIN, LEFT JOIN)
- Aggregate functions (COUNT, SUM, AVG)
- Subqueries (correlated and uncorrelated)
- Common Table Expressions (CTEs, recursive CTEs)
- Window functions (ROW_NUMBER, RANK, DENSE_RANK)
- Transactions (BEGIN, COMMIT, ROLLBACK)
- Indexes for performance
- Advanced features (CASE, string/date functions, COALESCE)
- Views

**Run:**
```bash
silica tutorial.db < tutorial.sql
```

### `advanced_features.sql`: more of the SQL

- Isolation levels
- Window functions: ROW_NUMBER, RANK, DENSE_RANK
- WITH, also recursive
- JSON and JSONB with `->`, `->>`, `@>` and `?`
- Full-text search with TSVECTOR, TSQUERY and ts_rank
- HASH and GIN indexes
- Views and CREATE TABLE AS
- UNION, INTERSECT and EXCEPT
- CHECK, UNIQUE and foreign keys with CASCADE
- EXPLAIN and EXPLAIN ANALYZE

**Run:**
```bash
silica advanced_demo.db < advanced_features.sql

# Or interactively to see each feature:
silica advanced_demo.db
silica> .read advanced_features.sql
```

**Clean up:**
```bash
rm -f quickstart.db tutorial_simple.db tutorial.db advanced_demo.db *.db-wal
```

## Zig Examples

- [`embedded.zig`](embedded.zig): a whole program with a database, as the README shows it
- [`guide.zig`](guide.zig): the functions of [Getting Started](../docs/GETTING_STARTED.md)
- [`api.zig`](api.zig): those of the [API reference](../docs/API_REFERENCE.md), and a test that cuts the power
- [`shop`](shop): a small shop that takes orders, and a simulation that cuts its power again and again. `zig build
  simulate` runs it, and [Test Your Program Against Power Cuts](../docs/CRASH_TESTS.md) tells more

`zig build test-examples` runs everything here, and the statements of the documents. CI does too.

## Contributing Examples

Have a useful example? Contributions welcome! Please ensure:
1. Examples are well-commented and self-contained
2. SQL scripts include cleanup steps
3. Code examples include error handling
4. README documents usage and expected output

## See Also

- [Getting Started](../docs/GETTING_STARTED.md)
- [SQL Reference](../docs/SQL_REFERENCE.md)
