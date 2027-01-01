# Silica SQL Reference

The statements, types, functions and operators of Silica. What is not here is an error. The SQL
follows PostgreSQL, and [the README](../README.md#what-is-not-there) lists what is missing most.

---

## Table of Contents

- [Data Definition Language (DDL)](#data-definition-language-ddl)
- [Data Manipulation Language (DML)](#data-manipulation-language-dml)
- [Data Query Language (DQL)](#data-query-language-dql)
- [Transaction Control](#transaction-control)
- [Data Types](#data-types)
- [Operators](#operators)
- [Built-in Functions](#built-in-functions)
- [Indexes](#indexes)
- [Views](#views)
- [Triggers](#triggers)
- [Functions](#functions)
- [Extensions](#extensions)
- [Row Level Security](#row-level-security)
- [Roles and Privileges](#roles-and-privileges)
- [System Catalog](#system-catalog)
- [Limits](#limits)
- [Coming from Another Database](#coming-from-another-database)

---

## Data Definition Language (DDL)

### CREATE TABLE

```text
CREATE TABLE table_name (
    column_name data_type [constraints],
    ...
    [LIKE other_table [{INCLUDING | EXCLUDING} what] ...]
    [table_constraints]
);
```

**Column constraints:**
- `PRIMARY KEY` — Unique identifier, creates B+Tree index
- `NOT NULL` — Disallow NULL values
- `UNIQUE [NULLS [NOT] DISTINCT]` — Unique constraint, creates B+Tree index
- `CHECK (expression)` — A condition that no row may break. It can name the columns of the row, and no
  subquery or aggregate. NULL is no violation. A column can have several.
- `DEFAULT value` — What a row gets that is inserted without a value for the column: any expression
  without columns, such as `0`, `CURRENT_TIMESTAMP` or `gen_random_uuid()`
- `GENERATED ALWAYS AS (expression) [STORED | VIRTUAL]` — Computed from the columns that are not generated. The rows
  keep the value of a `VIRTUAL` column too, so it takes as much room as a `STORED` one, and `.dump` writes `STORED`
- `GENERATED {ALWAYS | BY DEFAULT} AS IDENTITY [(options)]` — Numbered, see "Columns That Number the Rows"
- `REFERENCES table [(column)] [MATCH FULL | MATCH SIMPLE] [ON DELETE action] [ON UPDATE action]` — The value has to
  be in this column of a row of the other table, see "Foreign keys"

**Table constraints**, which stand behind the columns or between them:
- `PRIMARY KEY (col1, col2, ...) [INCLUDE (column, ...)]` — No two rows have the same values in all of these
  columns, and none has NULL in one of them
- `UNIQUE [NULLS [NOT] DISTINCT] (col1, col2, ...) [INCLUDE (column, ...)]` — No two rows have the same values in all
  of these columns. A row with NULL in one of them is like no other row, but with `NULLS NOT DISTINCT` a NULL is a
  value like any other: `UNIQUE NULLS NOT DISTINCT (user_id, deleted_at)` lets one row of a user in that is not deleted.
  The columns of INCLUDE do not belong to the key, and are in its [index](#create-index) too.
- `CHECK (expression)` — Table-level check
- `FOREIGN KEY (col1, ...) REFERENCES table [(col1, ...)] [MATCH FULL | MATCH SIMPLE] [ON DELETE action]
  [ON UPDATE action]` — The same for several columns together
- `EXCLUDE [USING method] (column WITH operator, ...) [WHERE (condition)]` — No two rows for which all of the
  operators are true, see "Rows that exclude each other"

**Names of constraints:**

Each constraint but NOT NULL can have a name: `CONSTRAINT price_is_positive CHECK (price > 0)`. Without
one it gets the name that PostgreSQL would give it, with the table and the columns in it: `users_pkey`,
`users_email_key`, `users_age_check`, `posts_user_id_fkey`. The errors say it, `ON CONFLICT ON CONSTRAINT`
and `ALTER TABLE` use it, and a client gets it in a field of its own. The index of a PRIMARY KEY,
UNIQUE or EXCLUDE has the same name. A table that gets another name keeps the names of its constraints.

**Foreign keys:**

A row names a row of another table, or of its own one. The columns that it names have to be the PRIMARY
KEY, UNIQUE, or those of a unique index. Without a list of them it is the PRIMARY KEY. A row with NULL
in one of its columns names none. The types have to be the same, or wider in the other table: an
INTEGER can name a NUMERIC or a REAL, a DATE a TIMESTAMP or a TIMESTAMPTZ, and these two each other.

What happens to the rows that name a row, if it is deleted or gets another key:

| Action | |
|---|---|
| `NO ACTION` | An error, unless another row has the key at the end of the statement. The default. |
| `RESTRICT` | An error |
| `CASCADE` | They are deleted too, or get the new key |
| `SET NULL` | Their columns get NULL |
| `SET DEFAULT` | Their columns get their DEFAULT, which has to name a row again |

`ON DELETE SET NULL (author_id)` and `ON DELETE SET DEFAULT (author_id)` change only the named ones of several columns.
So `FOREIGN KEY (tenant_id, author_id) REFERENCES users ON DELETE SET NULL (author_id)` leaves a post with its tenant.

All is checked at the end of a statement, so a row can name one that the same statement writes. A
COPY is one too, however long its data is. An action fires the triggers of the other table, and row
security does not hold it back.

A row with NULL in one of the columns names no row, whatever the others have. With `MATCH FULL` that is so only if all
of them are NULL, and a row with NULL in some of them is an error.

A foreign key that is `DEFERRABLE INITIALLY DEFERRED` is checked when the transaction commits. Until
then, a row can name one that is not there yet, and a row that others name can go and come back. If a
key is still broken at the end, COMMIT is an error and takes the transaction back. With `DEFERRABLE`
alone, that is so after `SET CONSTRAINTS`, see below. The actions `CASCADE`, `RESTRICT`, `SET NULL` and
`SET DEFAULT` never wait.

**Keys that wait:**

A `PRIMARY KEY` or `UNIQUE` can be `DEFERRABLE` too. Two rows can have the same values then while a transaction runs,
and one of them has to get others before it commits:

```sql
CREATE TABLE tasks (id INTEGER PRIMARY KEY, position INTEGER UNIQUE DEFERRABLE INITIALLY DEFERRED);
INSERT INTO tasks VALUES (1, 1), (2, 2);
BEGIN;
UPDATE tasks SET position = 2 WHERE id = 1;
UPDATE tasks SET position = 1 WHERE id = 2;
COMMIT;
```

`DEFERRABLE` alone looks at the end of each statement, until `SET CONSTRAINTS` says otherwise. As in PostgreSQL, a
foreign key cannot name such a key, `ON CONFLICT` cannot use one, and a query with `GROUP BY` of such a primary key has
to name the other columns too. A CHECK never waits.

An action looks for the rows that name a row. Make an index on the columns of a foreign key if the
table is large: there is none by itself, and without one, each deleted row costs a look at the whole
table.

**Rows that exclude each other:**

`EXCLUDE` is a UNIQUE with other operators than `=`. With this one, a room has one booking at a time, whoever asks
first, and one that is cancelled does not count:

```sql
CREATE TABLE stays (
  room INTEGER,
  during TSTZRANGE,
  cancelled BOOLEAN NOT NULL DEFAULT false,
  EXCLUDE USING gist (room WITH =, during WITH &&) WHERE (NOT cancelled)
);
INSERT INTO stays VALUES (7, '[2024-03-01 15:00+00,2024-03-03 11:00+00)') ON CONFLICT DO NOTHING;
```

The operators are `=`, `<>`, and for [ranges](#range-types) `&&` and `-|-`. All but `=` need `USING gist`. A row with
NULL or an empty range in one of the columns is in nobody's way. The error has the SQLSTATE 23P01. `ON CONFLICT DO
NOTHING` leaves such a row out, and `DO UPDATE` is not possible. `DEFERRABLE` works as for a UNIQUE. An UPDATE of
several rows looks at them when all are written, so that they can move together.

**The columns of another table:**

`LIKE other_table` stands for the columns of a table or a view, with their types and NOT NULL. What else
comes with them is a choice: `INCLUDING DEFAULTS`, `GENERATED`, `IDENTITY`, `CONSTRAINTS`, which are the
CHECKs, `INDEXES`, which are the PRIMARY KEY, UNIQUE and EXCLUDE too, `COMMENTS`, or `ALL` of them.
`INCLUDING ALL EXCLUDING INDEXES` leaves some out. Foreign keys never come with it. The two tables have
nothing to do with each other after that, but for the numbers of a SERIAL column: with its DEFAULT, both
take them from the same sequence. An identity column gets a sequence of its own.

**Examples:**
```sql
CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    email TEXT CHECK (email LIKE '%@%'),
    age INTEGER CHECK (age >= 0 AND age < 150),
    created_at TIMESTAMP DEFAULT current_timestamp
);

CREATE TABLE posts (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    title TEXT NOT NULL CHECK (length(title) > 0),
    content TEXT,
    status TEXT DEFAULT 'draft' CHECK (status IN ('draft', 'published', 'archived')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE old_posts (LIKE posts INCLUDING ALL, archived_at TIMESTAMP);
```

`CREATE UNLOGGED TABLE` makes a table like any other: its rows are as safe as those of the others, and it is not
faster.

Silica stores all rows in one way. What PostgreSQL has to choose another one is checked and changes nothing, so that
the files of the tools work: `WITH (fillfactor = 70, autovacuum_enabled = off, ...)`, `USING heap`,
`TABLESPACE pg_default`, and `STORAGE external` and `COMPRESSION pglz` behind the type of a column. ALTER TABLE has
them too, with `SET (...)`, `RESET (...)`, `SET LOGGED`, `SET STATISTICS 100`, `CLUSTER ON index` and
`REPLICA IDENTITY FULL`, and so have CREATE INDEX, ALTER INDEX, CREATE TABLE AS and CREATE MATERIALIZED VIEW. A
name or a value that PostgreSQL does not know is an error.

### CREATE TABLE AS

```text
CREATE [TEMP] TABLE [IF NOT EXISTS] table_name [(column_name, ...)] [ON COMMIT ...] AS query
    [WITH [NO] DATA];
SELECT columns INTO [TEMP] [TABLE] table_name FROM ...;
```

A new table with the columns and the rows of a query. It has no constraint, no DEFAULT and no index of the tables
that the query reads. `WITH NO DATA` leaves it empty. `SELECT ... INTO` does the same. In PL/pgSQL, INTO names
variables instead.

```sql
CREATE TABLE drafts AS SELECT id, title FROM posts WHERE status = 'draft';
SELECT id, title INTO old_drafts FROM posts WHERE status = 'draft';
```

### Temporary Tables

```text
CREATE { TEMP | TEMPORARY } TABLE table_name (...)
    [ON COMMIT { PRESERVE ROWS | DELETE ROWS | DROP }];
CREATE [OR REPLACE] { TEMP | TEMPORARY } VIEW view_name AS query;
CREATE { TEMP | TEMPORARY } SEQUENCE sequence_name;
DISCARD { TEMP | TEMPORARY };
```

Only the session that has made a temporary table can use it, and it is gone when the session ends. Each session can
have its own one with the same name.

```sql
CREATE TEMP TABLE wanted (id INTEGER PRIMARY KEY) ON COMMIT DROP;
INSERT INTO wanted VALUES (1), (2);
DELETE FROM posts USING wanted WHERE posts.id = wanted.id;
```

- `ON COMMIT DELETE ROWS` empties the table at the end of each transaction, and `ON COMMIT DROP` drops it at the end
  of this one. Without a BEGIN, that is the end of the statement.
- A temporary table comes before one with the same name in the search path. `public.users` still is the other one,
  and `pg_temp.users` is always the temporary one.
- `CREATE TYPE pg_temp.mood` and `CREATE FUNCTION pg_temp.twice` make a temporary type and function. The function is
  only found with `pg_temp` before its name.
- A view that reads something temporary is temporary too, and a notice says so.
- A foreign key cannot tie a temporary table to one that stays.
- `DISCARD TEMP` drops all that is temporary, and so does `DISCARD ALL`, which poolers of connections send.
- `.dump` leaves out what is temporary.

The rows are in the file of the database, as those of other tables. So a transaction that writes to a temporary table
is the one writer that a database can have, and a READ ONLY transaction cannot write to it. In PostgreSQL, both is
possible.

### Partitions

A large table can be divided into partitions, by the values of a column. A partition is a table of its own. The table
that is divided has no rows itself: each row goes to the partition that takes its value, and a query reads only the
partitions that can have what it looks for.

```sql
CREATE TABLE measurement (
    id BIGSERIAL,
    at DATE NOT NULL,
    value INTEGER,
    PRIMARY KEY (id, at)
) PARTITION BY RANGE (at);

CREATE TABLE measurement_2026 PARTITION OF measurement FOR VALUES FROM ('2026-01-01') TO ('2027-01-01');
CREATE TABLE measurement_2027 PARTITION OF measurement FOR VALUES FROM ('2027-01-01') TO ('2028-01-01');
CREATE TABLE measurement_rest PARTITION OF measurement DEFAULT;

INSERT INTO measurement (at, value) VALUES ('2026-05-01', 7);  -- Goes to measurement_2026
SELECT * FROM measurement WHERE at >= '2027-03-01';            -- Does not read measurement_2026
DROP TABLE measurement_2026;                                   -- A year goes at once
```

| Key | A partition takes |
|-----|-------------------|
| `PARTITION BY RANGE (at)`, also of several columns | `FOR VALUES FROM (...) TO (...)`, with the first value and without the last. `MINVALUE` and `MAXVALUE` stand for no end. |
| `PARTITION BY LIST (country)` | `FOR VALUES IN ('KR', 'JP', NULL)` |
| `PARTITION BY HASH (id)`, also of several columns | `FOR VALUES WITH (MODULUS 4, REMAINDER 0)`. The rows spread evenly, and to the same partitions as in PostgreSQL, but for the types JSONB, arrays, ranges, enums and rows. |
| RANGE or LIST | `DEFAULT`: what no other partition takes. |

The key can be an expression in parentheses or the call of a function, such as `LIST (lower(country))`. A partition can
be divided again: `CREATE TABLE ... PARTITION OF ... FOR VALUES ... PARTITION BY ...`. Without a partition for it, a row
is an error (23514).

**What the table has, its partitions have too**, those that come later as well: columns, NOT NULL, CHECK, keys, indexes,
foreign keys and row triggers. A partition can have more of its own, and another DEFAULT. A PRIMARY KEY and a UNIQUE
must have all columns of the partition key. A foreign key can name a partitioned table.

- `UPDATE` moves a row to another partition if its key changes.
- `INSERT INTO measurement_2026` works too, and takes only rows of that partition. So does `COPY`.
- `ALTER TABLE measurement ...` changes the table and all partitions. `TRUNCATE`, `DROP TABLE`, `ANALYZE` and `REINDEX`
  work on all of them too.
- `FROM ONLY measurement` has no rows, as no row is in the table itself.
- `tableoid::regclass` is the partition that has a row.

A table can become a partition, and a partition a table of its own again:

```sql
ALTER TABLE measurement ATTACH PARTITION old_values FOR VALUES FROM ('2020-01-01') TO ('2021-01-01');
ALTER TABLE measurement DETACH PARTITION measurement_2027;
```

`ATTACH PARTITION` looks at all rows of the table and of the DEFAULT partition. The table needs the same columns, and
the constraints of the other one. It gets the indexes and foreign keys that it lacks.

`\d+` of psql, `pg_partition_tree('measurement')`, `pg_partitioned_table`, `pg_inherits` and
`pg_get_partkeydef('measurement'::regclass)` show the partitions. `pg_dump` and `.dump` write them.

Differences to PostgreSQL:

- The columns of a partition always have the order of the table. `ATTACH PARTITION` of a table with another order writes
  its rows anew.
- A foreign key of a partition has the name of the one of the table, and follows when that gets another name.
- `DETACH PARTITION ... CONCURRENTLY` does the same as without the word. So nothing is left for `FINALIZE`.
- There is no other inheritance: `INHERITS` is an error.

### ALTER TABLE

```text
ALTER TABLE [IF EXISTS] table_name action [, action ...];
ALTER TABLE [IF EXISTS] table_name RENAME TO new_table_name;
ALTER TABLE [IF EXISTS] table_name RENAME [COLUMN] old_name TO new_name;
ALTER TABLE [IF EXISTS] table_name RENAME CONSTRAINT old_name TO new_name;
```

An action is one of these:

```text
ADD [COLUMN] [IF NOT EXISTS] column_name data_type [constraints]
DROP [COLUMN] [IF EXISTS] column_name [CASCADE | RESTRICT]
ALTER [COLUMN] column_name [SET DATA] TYPE data_type [USING expression]
ALTER [COLUMN] column_name { SET DEFAULT value | DROP DEFAULT | SET NOT NULL | DROP NOT NULL }
ALTER [COLUMN] column_name ADD GENERATED {ALWAYS | BY DEFAULT} AS IDENTITY [(options)]
ALTER [COLUMN] column_name { SET GENERATED {ALWAYS | BY DEFAULT} | SET option | RESTART [WITH number] } ...
ALTER [COLUMN] column_name DROP IDENTITY [IF EXISTS]
ALTER [COLUMN] column_name DROP EXPRESSION [IF EXISTS]
ADD [CONSTRAINT name] { PRIMARY KEY (column_name, ...) [INCLUDE (column_name, ...)]
    | UNIQUE [NULLS [NOT] DISTINCT] (column_name, ...) [INCLUDE (column_name, ...)]
    | CHECK (expression) | FOREIGN KEY (column_name, ...) REFERENCES other_table ...
    | EXCLUDE [USING method] (column_name WITH operator, ...) ... } [NOT VALID]
ADD [CONSTRAINT name] {PRIMARY KEY | UNIQUE} USING INDEX index_name
DROP CONSTRAINT [IF EXISTS] name [CASCADE | RESTRICT]
VALIDATE CONSTRAINT name
ALTER CONSTRAINT foreign_key_name [[NOT] DEFERRABLE] [INITIALLY {DEFERRED | IMMEDIATE}]
{ ENABLE | DISABLE } ROW LEVEL SECURITY
```

If one action of a statement fails, none is done. They are done in the order of PostgreSQL, whatever
their order in the statement: first what goes, then new types, new columns, NOT NULL, keys, and the
other constraints and defaults. So a constraint can be about a column that comes behind it.

`ADD COLUMN` with a constraint or a DEFAULT, `DROP COLUMN` and most new types write all rows again. A
column that a foreign key names or that a view, a generated column, a policy or a trigger reads can be dropped only
with `CASCADE`, and these go with it. If a column of a foreign key itself goes, so does the foreign key.

What names the table or a column follows `RENAME`: views, foreign keys, CHECKs, policies and triggers, also the policies
of other tables. The body of a function does not, as in PostgreSQL. A policy or a view that could mean something else
with the new name stops the RENAME with an error.

`DROP EXPRESSION` makes a usual column of a generated one, with the values that it has.

`TYPE` makes the values as an INSERT into the new column would: an INTEGER becomes a NUMERIC or a TEXT.
A TEXT does not become an INTEGER by itself, so that needs `USING column_name::INTEGER`. The expression
can read all columns of the row, as they were before the statement. The indexes, constraints and foreign
keys of the column have to fit its new values. A DEFAULT gets the new type too, and has to be dropped
first if its value cannot. The column of a policy, of the condition of a trigger, of a generated column or of a
[view](#create-view) keeps its type.

`ADD CONSTRAINT` looks at all rows first, and changes nothing if one of them breaks it. `ADD PRIMARY KEY` makes its
columns NOT NULL. A CHECK or a foreign key that is `NOT VALID` holds for new and changed rows, and
`VALIDATE CONSTRAINT` looks at the others later. `DROP CONSTRAINT` of a key that a foreign key needs is an error,
unless `CASCADE` drops the foreign key too.

`USING INDEX` makes a constraint of a unique index of the table. The index gets the name of the constraint. It has to
be about columns only, in ascending order and without WHERE.

**Examples:**
```sql
ALTER TABLE users ADD COLUMN phone TEXT;
ALTER TABLE users DROP COLUMN phone, ADD COLUMN IF NOT EXISTS age INTEGER DEFAULT 0;
ALTER TABLE users ALTER COLUMN age TYPE NUMERIC(5, 1), ALTER COLUMN age DROP DEFAULT;
ALTER TABLE users ALTER COLUMN age TYPE INTEGER USING round(age)::INTEGER;
ALTER TABLE users RENAME TO accounts;
ALTER TABLE users RENAME COLUMN username TO login;
ALTER TABLE posts ADD CONSTRAINT one_title UNIQUE (user_id, title);
ALTER TABLE posts DROP CONSTRAINT posts_title_check;
```

### CREATE SEQUENCE

```text
CREATE SEQUENCE [IF NOT EXISTS] name [AS {SMALLINT | INTEGER | BIGINT}] [option ...];
ALTER SEQUENCE [IF EXISTS] name { option ... | RESTART [WITH number] | RENAME TO new_name };
DROP SEQUENCE [IF EXISTS] name [, ...] [CASCADE | RESTRICT];
```

A sequence gives one number after the other, see "Sequence Functions". It is no table, but no table, view or
index can have the same name. The options:

| Option | |
|---|---|
| `INCREMENT [BY] number` | What is between two numbers, 1 without it. The numbers go down if it is negative. |
| `MINVALUE number`, `MAXVALUE number` | The first and last number of all. With `NO` before the word, those of the type |
| `START [WITH] number` | The first one that it gives, without it the smallest, or the largest if they go down |
| `CYCLE` | It begins again at the other end after the last one. Without it, that is an error. |
| `OWNED BY table.column` | It goes when the column goes. `OWNED BY NONE` ends that. |
| `CACHE number` | Changes nothing |

A number stays taken if the statement that took it fails or its transaction is rolled back, so there can be gaps.
Only one session at a time takes numbers, as with all other changes: a transaction that has taken one makes the
others wait. `DROP SEQUENCE` is an error if a column has it for its DEFAULT or a view reads it, unless `CASCADE`
drops these too.

A sequence can be read like a table with one row: `last_value`, the last number or the one that comes first,
`log_cnt`, which is always 0, and `is_called`, false as long as it has given none. INSERT, UPDATE and DELETE cannot
change it.

**Examples:**
```sql
CREATE SEQUENCE invoice_numbers START WITH 1000;
CREATE TABLE invoices (
    number INTEGER PRIMARY KEY DEFAULT nextval('invoice_numbers'),
    total NUMERIC(10, 2)
);
INSERT INTO invoices (total) VALUES (12.50) RETURNING number;  -- 1000
ALTER SEQUENCE invoice_numbers RESTART WITH 2000;
SELECT last_value, is_called FROM invoice_numbers;             -- 2000, false
```

### DROP TABLE

```text
DROP TABLE [IF EXISTS] table_name [, ...] [CASCADE | RESTRICT];
TRUNCATE [TABLE] table_name [, ...] [RESTART IDENTITY | CONTINUE IDENTITY] [CASCADE | RESTRICT];
```

`DROP TABLE` is an error if another table has a foreign key to this one, or if a view reads it, unless the
statement names those tables too. The error says what they are. `CASCADE` drops these foreign keys and
views, and the views on the views. All that the statement names is dropped, or nothing.

`TRUNCATE` removes all rows. It is an error for a table that others have a foreign key to, whatever their
rows are, unless the statement names them too. `CASCADE` empties them as well.

**Examples:**
```sql
DROP TABLE temp_data;
DROP TABLE IF EXISTS old_table, older_table CASCADE;
TRUNCATE users, posts RESTART IDENTITY;
```

### CREATE TYPE

```text
CREATE TYPE name AS ENUM ('label' [, ...]);
ALTER TYPE name ADD VALUE [IF NOT EXISTS] 'label' [{BEFORE | AFTER} 'other label'];
ALTER TYPE name RENAME VALUE 'label' TO 'new label';

CREATE TYPE name AS (field type [, ...]);
ALTER TYPE name ADD ATTRIBUTE field type [, ...];
ALTER TYPE name DROP ATTRIBUTE [IF EXISTS] field [CASCADE];
ALTER TYPE name ALTER ATTRIBUTE field TYPE type;
ALTER TYPE name RENAME ATTRIBUTE field TO new_field;

ALTER TYPE name RENAME TO new_name;
DROP TYPE [IF EXISTS] name [, ...] [CASCADE | RESTRICT];
```

The first form makes a type for columns whose values are one of the labels, see [Enum Types](#enum-types). The
second one makes a type whose values are rows, see [Composite Types](#composite-types).

- `ADD VALUE` takes as long for a large table as for a small one. The new label can be used at once, also in the
  same transaction.
- `RENAME VALUE` writes the rows that have the label. Defaults, CHECKs and views follow. If a policy, a trigger
  or a function has the label, it is an error.
- `RENAME TO` goes into the columns, defaults, CHECKs, views, and the parameters and results of functions. The body of
  a function keeps the old name, as in PostgreSQL. If a policy or a trigger has it, it is an error.
- `DROP TYPE` is an error as long as a column has the type, or an expression, a view or a function names it. The
  error says which. `CASCADE` drops all of them, the columns with their values. A label cannot be dropped.
- The statements for fields change the values in all tables. `ALTER ATTRIBUTE` is an error if a column has the type.
  `DROP ATTRIBUTE` with `CASCADE` drops the views, indexes and CHECKs that read the field.

A type cannot have the name of a table or a view, and the other way round.

### CREATE DOMAIN

```text
CREATE DOMAIN name [AS] type
    [DEFAULT expression] [NOT NULL] [[CONSTRAINT constraint] CHECK (condition)] ...;
ALTER DOMAIN name {SET DEFAULT expression | DROP DEFAULT | SET NOT NULL | DROP NOT NULL};
ALTER DOMAIN name ADD [CONSTRAINT constraint] CHECK (condition) [NOT VALID];
ALTER DOMAIN name VALIDATE CONSTRAINT constraint;
ALTER DOMAIN name DROP CONSTRAINT [IF EXISTS] constraint;
ALTER DOMAIN name RENAME CONSTRAINT constraint TO new_name;
ALTER DOMAIN name RENAME TO new_name;
DROP DOMAIN [IF EXISTS] name [, ...] [CASCADE | RESTRICT];
```

Makes a type that has only some of the values of another one. `VALUE` is the value in a condition. See
[Domains](#domains).

- `SET NOT NULL`, `ADD CHECK` and `VALIDATE CONSTRAINT` read all columns of the domain, and are an error if one has
  a value that does not fit. With `NOT VALID`, only new values are checked.
- A condition cannot have a subquery.
- `DROP DOMAIN` is an error as long as a column or another domain has the type, or an expression, a view or a
  function names it. `CASCADE` drops all of them, the columns with their values.

### CREATE CAST

```text
CREATE CAST (type AS other_type) { WITH FUNCTION name[(type)] | WITH INOUT | WITHOUT FUNCTION }
    [AS ASSIGNMENT | AS IMPLICIT];
DROP CAST [IF EXISTS] (type AS other_type) [CASCADE | RESTRICT];
```

Says how a value of one type becomes one of another, where Silica has no way of its own. One of the types has to be
yours:

```sql
CREATE TYPE size AS ENUM ('small', 'large');
CREATE FUNCTION inches(size) RETURNS INTEGER LANGUAGE sql IMMUTABLE
AS $$ SELECT CASE $1 WHEN 'small' THEN 10 ELSE 20 END $$;
CREATE CAST (size AS INTEGER) WITH FUNCTION inches(size) AS ASSIGNMENT;

SELECT 'large'::size::INTEGER;
```

- `WITH FUNCTION` calls a function with one argument. `WITH INOUT` reads the text of the value as the other type, and
  `WITHOUT FUNCTION` is for types that are texts already.
- Without the last words, only `CAST` and `::` use it. With `AS ASSIGNMENT` or `AS IMPLICIT`, INSERT, UPDATE and MERGE
  do so too when the value goes to a column of the other type.
- An implicit cast does not help to find a function or an operator, as it does in PostgreSQL. Such a statement is an
  error.
- A cast of a domain is kept, for `pg_dump` and for programs that read `pg_cast`, and not used, as in PostgreSQL.
- `DROP CAST` is an error as long as a view or another expression in the catalog needs the cast. So is `DROP FUNCTION`
  of its function. `CASCADE` drops them too.

### CREATE SCHEMA

```text
CREATE SCHEMA [IF NOT EXISTS] name;
ALTER SCHEMA name RENAME TO new_name;
DROP SCHEMA [IF EXISTS] name [, ...] [CASCADE | RESTRICT];

ALTER TABLE [IF EXISTS] name SET SCHEMA schema;
ALTER { SEQUENCE | TYPE | DOMAIN } name SET SCHEMA schema;
```

A schema has tables, views, indexes, sequences, types, domains and functions of its own. Two schemas can have
something with the same name:

```sql
CREATE SCHEMA app;
CREATE TYPE app.mood AS ENUM ('sad', 'ok');
CREATE TABLE app.users (id SERIAL PRIMARY KEY, name TEXT, mood app.mood DEFAULT 'ok');
CREATE TABLE users (id INTEGER REFERENCES app.users);

INSERT INTO app.users (name) VALUES ('Kim');
SELECT users.name FROM app.users WHERE app.users.id = 1;
```

Every database begins with `public`. An index is in the schema of its table, and so is the sequence of a SERIAL
column.

**The search path** says where a name without a schema is. It is `public` at first. Something new goes into the
first schema of the path that is there:

```sql
SET search_path = app, public;
SELECT name FROM users;         -- app.users
SELECT id FROM public.users;
SELECT current_schema(), current_schemas(true);
```

- `SET SCHEMA 'app'` is the same as `SET search_path = app`. A client can give the path when it connects, with
  `search_path` or with `options=-c search_path=app`.
- `pg_catalog`, with the functions and types that are always there, comes first, also if the path does not have
  it. A schema in the path that is not there is no error.
- A view, a DEFAULT, a CHECK, an index and a policy keep what they have found when they were made. The body of a
  function looks its names up when it runs. `CREATE FUNCTION ... SET search_path = app` gives it a path of its own.

What else to know:

- `DROP SCHEMA` is an error as long as something is in the schema. `CASCADE` drops all of it, with what needs it in
  other schemas.
- `SET SCHEMA` takes the indexes of a table, the sequences of its columns, its triggers and its policies with it.
- Only an empty schema can get another name.
- `FROM users, app.users` needs an alias for one of them, because both are called `users`.
- The name of a schema cannot have a point or begin with `pg_`. `information_schema` and `pg_catalog` take nothing
  new.
- `CREATE SCHEMA ... AUTHORIZATION role` gives it another [owner](#roles-and-privileges).

### COMMENT ON

```text
COMMENT ON { TABLE | VIEW | INDEX | SEQUENCE | TYPE | DOMAIN | SCHEMA } name IS { 'text' | NULL };
COMMENT ON COLUMN table_or_view_name.column_name IS { 'text' | NULL };
COMMENT ON { FUNCTION | PROCEDURE | ROUTINE } name [(type, ...)] IS { 'text' | NULL };
COMMENT ON { CONSTRAINT | TRIGGER | POLICY } name ON table_name IS { 'text' | NULL };
COMMENT ON CONSTRAINT name ON DOMAIN domain_name IS { 'text' | NULL };
COMMENT ON CAST (type AS other_type) IS { 'text' | NULL };
```

The comment stays with the object when that gets another name, and goes with it. `.dump` writes it, and
`\dt+` and the like in psql show it, as `pg_description` and `obj_description` have it.

### Statements of a Dump of PostgreSQL

`pg_dump` writes some statements that mean nothing here. They are taken, and change nothing:

- `OWNER TO someone` if there is no such role. The object keeps its owner, and a notice says so.
- `ONLY` before the name of a table, as in `ALTER TABLE ONLY users` and `SELECT * FROM ONLY users`: no table
  inherits from another one.
- `SET` of the settings that it begins with. One of them leaves the search path empty until the end of the
  connection, as in PostgreSQL, so `users` is only found as `public.users` there.
- `ALTER DATABASE name OWNER TO role`, with any name. A file is one database, so `CREATE DATABASE` is an error, and
  `DROP DATABASE IF EXISTS` finds no other one.

`pg_dump`, `pg_dumpall` and `pg_restore` work with a server of Silica too, see
[Backup & Restore](OPERATIONS_GUIDE.md#backup--restore).

### CREATE INDEX

See [Indexes](#indexes) section.

---

## Data Manipulation Language (DML)

### INSERT

```text
INSERT INTO table_name [AS alias] [(column1, column2, ...)]
[OVERRIDING {SYSTEM | USER} VALUE]
{ VALUES (value1, value2, ...) [, ...] | SELECT ... }
[ON CONFLICT [index | ON CONSTRAINT name] DO NOTHING]
[ON CONFLICT {index | ON CONSTRAINT name} DO UPDATE SET column = value, ... [WHERE condition]]
[RETURNING columns];
```

Without a list of columns, the values are for the columns in their order. The last ones can be left out
and get their defaults. In a table with a SERIAL or a generated column, those are the ones to leave out:
give a value for each of the others, or name the columns. An identity column is not left out: write `DEFAULT`
in its place, or name the others.

A column that is `GENERATED ALWAYS AS IDENTITY` takes no value but `DEFAULT`, unless the statement says
`OVERRIDING SYSTEM VALUE`. `OVERRIDING USER VALUE` puts the next number in the place of each value for an
identity column. A generated column takes no value but `DEFAULT` either, in INSERT and in UPDATE.

The query of `INSERT ... SELECT` runs to its end before the first row is written, so it can read the
same table. If one of the rows cannot be written, none is.

`ON CONFLICT` is for a row whose key is there already. `DO NOTHING` leaves it out. `DO UPDATE` changes the
row that is there, if the condition is true for it: a column alone, or with the name of the table, is the one
of that row, and `excluded.column` is the value that was to be inserted. `index` is
`({column | function(...) | (expression)}, ...) [WHERE condition]`, and there has to be a unique index of these
columns and expressions. The condition is for one that has a WHERE itself, and is written as there. The constraint
has to be a PRIMARY KEY or UNIQUE. One statement can change a row only once.

**Examples:**
```sql
-- Single row
INSERT INTO users (id, username, email)
VALUES (1, 'alice', 'alice@example.com');

-- Multiple rows
INSERT INTO users (id, username, email) VALUES
    (2, 'bob', 'bob@example.com'),
    (3, 'carol', 'carol@example.com');

-- From SELECT
INSERT INTO archived_users
SELECT * FROM users WHERE last_login < current_timestamp - INTERVAL '1 year';

-- With RETURNING
INSERT INTO users (username, email)
VALUES ('dave', 'dave@example.com')
RETURNING id;  -- Returns the auto-generated id

-- Insert or change
INSERT INTO stock AS s (product, pieces) VALUES ('nails', 100)
ON CONFLICT (product) DO UPDATE SET pieces = s.pieces + excluded.pieces;
```

### UPDATE

```text
UPDATE table_name [[AS] alias]
SET { column = value | (column, ...) = (value, ...) | (column, ...) = (SELECT ...) } [, ...]
[FROM table [JOIN ...] [, ...]]
[WHERE condition]
[RETURNING columns];
```

- The tables behind FROM are joined with the changed one: put what ties them together into WHERE. A
  query or a condition inside of FROM cannot read the changed table, not even behind `LATERAL`.
- If several rows of the other tables fit a row, one of them counts, and which one is not defined.
- `RETURNING *` has the columns of the changed table first, then those of FROM.
- `DEFAULT` as a value is the default of the column.
- `column[2] = value` and `column[2:3] = array` change a part of an [array](#array-types), and
  `column['key'] = '1'` one of a JSONB.

**Examples:**
```sql
UPDATE users
SET email = 'newemail@example.com'
WHERE id = 1;

-- Expressions
UPDATE accounts
SET balance = balance - 100
WHERE id = 1;

-- Multiple columns
UPDATE posts
SET status = 'published', published_at = current_timestamp
WHERE id = 42;

-- With RETURNING
UPDATE users SET email = 'new@example.com' WHERE id = 1 RETURNING username;

-- With the rows of another table
UPDATE products AS p SET price = s.price
FROM suppliers s WHERE s.product_id = p.id AND s.price < p.price;

-- Several columns from one row
UPDATE orders o SET (total, pieces) = (
    SELECT sum(price), count(*) FROM order_items i WHERE i.order_id = o.id
);
```

### DELETE

```text
DELETE FROM table_name [[AS] alias]
[USING table [JOIN ...] [, ...]]
[WHERE condition]
[RETURNING columns];
```

The tables behind USING are joined with the one that loses rows, as those of `UPDATE ... FROM` are.

**Examples:**
```sql
DELETE FROM users WHERE id = 1;
DELETE FROM posts WHERE created_at < current_timestamp - INTERVAL '1 year';
DELETE FROM users WHERE id IN (SELECT user_id FROM banned_users);
DELETE FROM users u USING banned_users b WHERE b.user_id = u.id;

-- With RETURNING
DELETE FROM users WHERE id = 1 RETURNING username, email;
```

### MERGE

Compares the rows of a table with the rows of a source, and changes, deletes or inserts rows.

```text
MERGE INTO target [[AS] alias]
USING { table | (SELECT ...) | (VALUES ...) } [[AS] alias] [JOIN ...]
ON condition
WHEN MATCHED [AND condition] THEN { UPDATE SET column = value, ... | DELETE | DO NOTHING }
WHEN NOT MATCHED [BY TARGET] [AND condition]
    THEN { INSERT [(columns)] VALUES (...) | INSERT DEFAULT VALUES | DO NOTHING }
WHEN NOT MATCHED BY SOURCE [AND condition]
    THEN { UPDATE SET column = value, ... | DELETE | DO NOTHING }
[RETURNING columns];
```

- For each row, the first clause counts whose condition is true.
- All expressions read the tables as they were before the statement.
- A row of the target that two rows of the source would change is an error.
- `NOT MATCHED` clauses read the columns of the source, `NOT MATCHED BY SOURCE` clauses those of the
  target.
- The rows find each other as in a join: with an `=` in ON each table is read once, and a source of few rows
  finds its partners through an index of the target. `NOT MATCHED BY SOURCE` reads the whole target.
- `RETURNING` gives each row that was inserted, updated or deleted, in the last case as it was. It can read the
  columns of both tables, and `merge_action()` is `INSERT`, `UPDATE` or `DELETE`. `*` has the columns of the source
  first, then those of the target. PostgreSQL has this since version 17.

**Example:**
```sql
MERGE INTO stock USING delivery ON stock.product = delivery.product
WHEN MATCHED THEN UPDATE SET pieces = stock.pieces + delivery.pieces
WHEN NOT MATCHED THEN INSERT VALUES (delivery.product, delivery.pieces);

-- With RETURNING
MERGE INTO stock USING delivery ON stock.product = delivery.product
WHEN MATCHED THEN UPDATE SET pieces = stock.pieces + delivery.pieces
WHEN NOT MATCHED THEN INSERT VALUES (delivery.product, delivery.pieces)
RETURNING merge_action(), stock.*;
```

---

### COPY

Reads the rows of a file or a client into a table, or writes them to one. It is the fast way for many
rows: a COPY is one statement and one commit.

**Syntax:**
```text
COPY table_name [(column1, column2, ...)] FROM { 'path' | STDIN } [[WITH] (option, ...)]
    [WHERE condition];
COPY table_name [(column1, column2, ...)] TO { 'path' | STDOUT } [[WITH] (option, ...)];
COPY (SELECT ...) TO { 'path' | STDOUT } [[WITH] (option, ...)];
```

A path is one of the machine where the database is. `STDIN` and `STDOUT` are the client:

- **In the shell**, the lines behind the statement are its data, up to one that has only `\.`. So the shell
  reads the files of `pg_dump`. `COPY ... TO STDOUT` writes its lines to the output and nothing else.
- **For a client of the server**, its driver has a call for it: `\copy` in psql, `copy_expert` in psycopg2,
  `cursor.copy` in psycopg, `CopyFrom` in pgx, `pg-copy-streams` in Node.js.
- **In a program**, `Database.copyFrom` reads from a `std.Io.Reader`, and `Database.copyTo` writes to a
  `std.Io.Writer`.

**Formats:** with `STDIN` and `STDOUT`, the default is `text`, as in PostgreSQL. **With a file it is `csv`**,
because older versions of Silica had no other one, so name the format for a file that PostgreSQL reads.

| | |
|---|---|
| `FORMAT text` | A line for each row and a tab between two values. `\N` is NULL, and a backslash stands before a tab, a line break or a backslash in a value. |
| `FORMAT csv` | A field in quotes can have delimiters and line breaks, and a doubled quote stands for one. It is never NULL, so `""` is an empty text. Blanks belong to the value. |
| `FORMAT binary` | The values in the binary format of the protocol, only for clients of the server. |

**Other options:**

| | |
|---|---|
| `HEADER [TRUE \| FALSE]` | The first line has the names of the columns. COPY FROM passes over it. |
| `HEADER MATCH` | It has to have exactly the names of the columns, only in COPY FROM. |
| `DELIMITER 'x'` | One byte between two values. A tab for text, a comma for CSV. |
| `NULL 'text'` | What stands for NULL. `\N` for text, an empty field for CSV. |
| `QUOTE 'x'`, `ESCAPE 'x'` | The quote of a CSV, and what stands before one in quotes. |
| `FORCE_QUOTE { * \| (columns) }` | COPY TO writes all values of these columns in quotes. |
| `FORCE_NOT_NULL { * \| (columns) }` | COPY FROM reads the text for NULL as that text. |
| `FORCE_NULL { * \| (columns) }` | COPY FROM reads the text for NULL as NULL also in quotes. |
| `ENCODING 'UTF8'` | The only one. |

The older way to write them, `COPY t FROM STDIN WITH CSV HEADER DELIMITER AS ';'`, works too.

Generated columns are left out. Columns that are not in the list get their DEFAULT. COPY FROM fires the
triggers for INSERT, and row security checks the new rows. An error leaves no rows in the table, and tells
the line: `COPY users, line 3, column age: "twelve"`.

Of the data of a client, 8 MB are collected before they are written, so a slow one holds nobody back until
then. Longer data is written in pieces of one transaction, and others that want to change something wait
for its end.

**Example:**
```sql
COPY users TO '/tmp/users.csv' WITH (HEADER);
COPY users (id, name) FROM '/tmp/names.csv' WITH (DELIMITER ';') WHERE id > 0;
COPY (SELECT id, name FROM users) TO STDOUT;
```

## Data Query Language (DQL)

### SELECT

```text
SELECT [DISTINCT] [DISTINCT ON (expression)] select_list
FROM table_name
[JOIN ...]
[WHERE condition]
[GROUP BY columns]
[HAVING condition]
[WINDOW window_name AS (window_spec)]
[ORDER BY columns [ASC|DESC]]
[LIMIT count]
[OFFSET count];
```

**Select list:**
- `*` — All columns
- `column_name` — Specific column
- `expression AS alias` — Computed column with alias. Without `AS`, most keywords can be the alias too, such as
  `value`, `type` or `name`. Those that could go on with the query need it, such as `AS "order"`.
- `table_name.*` — All columns from table

The list can be empty in EXISTS and in a whole statement: `EXISTS (SELECT FROM users WHERE age > 90)`.

**Examples:**
```sql
-- Basic
SELECT * FROM users;
SELECT id, username FROM users;

-- WHERE
SELECT * FROM users WHERE age > 25;
SELECT * FROM users WHERE username LIKE 'a%' AND email IS NOT NULL;

-- ORDER BY
SELECT * FROM users ORDER BY created_at DESC;
SELECT * FROM products ORDER BY category, price DESC;

-- LIMIT and OFFSET
SELECT * FROM posts ORDER BY created_at DESC LIMIT 10;
SELECT * FROM posts ORDER BY id LIMIT 10 OFFSET 20;  -- Page 3

-- DISTINCT
SELECT DISTINCT category FROM products;
SELECT DISTINCT ON (user_id) user_id, created_at FROM posts ORDER BY user_id, created_at DESC;
```

### JOINs

```sql
-- INNER JOIN (only matching rows)
SELECT users.username, posts.title
FROM users
INNER JOIN posts ON users.id = posts.user_id;

-- LEFT JOIN (all left rows, null-filled right if no match)
SELECT users.username, posts.title
FROM users
LEFT JOIN posts ON users.id = posts.user_id;

-- CROSS JOIN (Cartesian product)
SELECT * FROM colors CROSS JOIN sizes;

-- Multiple joins
SELECT users.username, posts.title, comments.content
FROM users
INNER JOIN posts ON users.id = posts.user_id
LEFT JOIN comments ON posts.id = comments.post_id;

-- Self join
SELECT e.name AS employee, m.name AS manager
FROM employees e
LEFT JOIN employees m ON e.manager_id = m.id;

-- Joins in parentheses come first: posts without a comment are left out, users are not
SELECT u.username, p.title, c.content
FROM users u
LEFT JOIN (posts p INNER JOIN comments c ON p.id = c.post_id) ON u.id = p.user_id;

-- The same without them: the inner join ends with the first ON
SELECT u.username, p.title, c.content
FROM users u
LEFT JOIN posts p INNER JOIN comments c ON p.id = c.post_id ON u.id = p.user_id;

-- With a name behind them, they are one table, whose columns can get names too
SELECT pc.title, pc.content AS comment
FROM (posts p INNER JOIN comments c ON p.id = c.post_id) AS pc (post, author, title, body);
```

`USING` joins the rows that have the same value in columns of the same name, and makes one column of the
two. `NATURAL` does it for all names that both sides have:

```sql
SELECT id, username, bio FROM users JOIN profiles USING (id);
SELECT id, u.username, p.bio FROM users u FULL JOIN profiles p USING (id);
SELECT * FROM users NATURAL LEFT JOIN profiles;
```

`*` has the shared columns first, and `id` alone is the shared column: the value of the side that has
one. `u.id` and `p.id` are still there. `USING (id) AS k` gives the shared columns a table name, so
that `k.id` works beside other tables with an `id`. `NATURAL` changes with every new column of a table,
so `USING` is the better choice for statements that stay.

A comma is a `CROSS JOIN` that comes after all others: `FROM a, b RIGHT JOIN c ON ...` joins `b` and
`c`, and then `a`. The condition of that JOIN cannot read `a`.

A query behind `LATERAL` reads the tables before it, and runs once for each of their rows. A function
in FROM does so without that word:

```sql
-- The last two posts of each user
SELECT u.username, last.title
FROM users u
CROSS JOIN LATERAL (
    SELECT title FROM posts WHERE user_id = u.id ORDER BY created_at DESC LIMIT 2
) AS last;

-- One row for each tag, and the articles without one
SELECT id, tag FROM articles LEFT JOIN unnest(tags) AS tag ON true;
```

**Functions in FROM:**

| Function | Rows |
|----------|------|
| `generate_series(first, last [, step [, zone]])` | Numbers or times. For two times, the step is an INTERVAL, whose days are those of the time zone |
| `generate_subscripts(array, 1 [, is_reverse])` | The places in an array: 1, 2 and so on |
| `unnest(array [, array ...])` | The elements, with a column for each array |
| `string_to_table(text, sep [, null])` | The parts of a text |
| `regexp_split_to_table(text, pattern [, flags])` | The parts between the matches |
| `json_array_elements(json)`, `json_array_elements_text(json)` | The elements, as a column `value` |
| `json_object_keys(json)` | The names of the fields |
| `json_each(json)`, `json_each_text(json)` | The fields, as `key` and `value` |
| `json_to_recordset(json) AS t (column type, ...)` | A row for each object of an array, with these columns |
| `json_to_record(json) AS t (column type, ...)` | One row from an object |
| `json_populate_recordset(row, json)` | A row for each object of an array, with the columns of `row` |
| `json_populate_record(row, json)` | One row from an object, with the columns of `row` |
| `regexp_matches(text, pattern [, flags])` | What the groups in the first match have, as an array, and for all matches with the flag `g` |

Those for JSON are there for JSONB too. In `FROM generate_series(1, 3) AS n`, `n` is the name of the table and
of its column, and `AS t (n)` names both. `WITH ORDINALITY` adds the number of the row:

```sql
SELECT day FROM generate_series(DATE '2024-03-01', DATE '2024-03-31', INTERVAL '1 week') AS day;
SELECT name, nr FROM unnest(ARRAY['zig', 'c']) WITH ORDINALITY AS t (name, nr);

-- Many rows with two parameters
INSERT INTO tags SELECT * FROM unnest(ARRAY[1, 2], ARRAY['zig', 'c']);

-- And with one, whatever the table has
INSERT INTO tags
SELECT * FROM jsonb_to_recordset('[{"id": 1, "tag": "zig"}, {"id": 2}]') AS t (id INTEGER, tag TEXT);
```

A column of `json_to_recordset` whose name is no key of the object is NULL. An array in the document can
become an array of the column, and an object stays JSON, or becomes a text or a value of a
[composite type](#composite-types).

`json_populate_record` and `json_populate_recordset` take the columns from their first argument, which is a row of a
table or a value of a composite type. What the object does not have comes from there too, so `NULL::tags` gives NULLs,
and a row of the table a changed copy of it:

```sql
INSERT INTO tags SELECT * FROM jsonb_populate_recordset(NULL::tags, '[{"id": 1, "tag": "zig"}, {"id": 2}]');

SELECT jsonb_populate_record(t, '{"tag": "new"}') FROM tags t;     -- (1,new) and (2,new)
```

These functions can stand in a SELECT list too, apart from `json_to_record` and `json_to_recordset`. There
they make several rows of one, and none where the set is empty. `(json_each(data)).key` is a column of a
function that has several, and `(json_each(data)).*` all of them. Several functions go side by side, and the
shorter ones end in NULLs:

```sql
SELECT id, unnest(tags) AS tag FROM articles;
SELECT unnest(tags) AS tag, count(*) FROM articles GROUP BY tag ORDER BY count(*) DESC;

-- Many rows with two parameters
INSERT INTO tags SELECT unnest(ARRAY[1, 2]), unnest(ARRAY['zig', 'c']);
```

They cannot be in WHERE, HAVING, CASE, COALESCE or the arguments of an aggregate function.

A function that gives one value can stand in FROM as well. It is a table with one row:

```sql
SELECT id, word FROM articles, upper(title) AS word;
SELECT * FROM current_schema();
```

A query in FROM can have a name, and names for its columns. A table can have them too:

```sql
SELECT author, n FROM (SELECT user_id, count(*) FROM posts GROUP BY user_id) AS p (author, n);
```

### The Order of Joins

FROM can name the tables in any order. With three or more of them, Silica begins where the conditions leave few rows,
and goes on with the table that adds the fewest:

```sql
SELECT sum(i.price)
FROM items i JOIN orders o ON o.id = i.order_id JOIN customers c ON c.id = o.customer_id
WHERE c.email = 'a@b.c';
```

This finds the customer, then the orders of the customer, and then their items, if `orders (customer_id)` and
`items (order_id)` have indexes. Silica knows how large the tables are, and guesses how many rows a condition leaves.
[ANALYZE](#vacuum-analyze-cluster-and-checkpoint) makes these guesses better.

An outer join stays where it is, and so do the tables of an UPDATE, a DELETE and a MERGE. A query that needs only its
first rows keeps the order of FROM if that has them first: one with LIMIT and without ORDER BY, or with an ORDER BY that
an index has. [EXPLAIN](#explain) shows the order, and `SET join_collapse_limit = 1` keeps that of FROM for all queries.

### VALUES

`VALUES` gives the rows that it has, and can stand where a SELECT can. Its columns are `column1`,
`column2` and so on. `TABLE users` is `SELECT * FROM users`.

```sql
VALUES (1, 'one'), (2, 'two') ORDER BY column1 DESC;

SELECT u.username, r.points
FROM users u JOIN (VALUES (1, 10), (2, 20)) AS r (user_id, points) ON r.user_id = u.id;

-- A row for each of two columns
SELECT u.id, c.name, c.value
FROM users u CROSS JOIN LATERAL (VALUES ('name', u.username), ('email', u.email)) AS c (name, value);
```

### GROUP BY and Aggregates

```text
SELECT column1, aggregate_function(column2)
FROM table_name
GROUP BY column1
[HAVING condition];
```

**Examples:**
```sql
-- COUNT
SELECT category, COUNT(*) FROM products GROUP BY category;

-- SUM, AVG
SELECT user_id, SUM(amount) AS total, AVG(amount) AS average
FROM orders
GROUP BY user_id;

-- HAVING
SELECT category, COUNT(*) as count
FROM products
GROUP BY category
HAVING COUNT(*) > 5;

-- Multiple aggregates
SELECT
    DATE(created_at) as date,
    COUNT(*) as total,
    COUNT(DISTINCT user_id) as unique_users,
    AVG(views) as avg_views
FROM posts
GROUP BY DATE(created_at);

-- By the name or the number of a column of the result, and by several groupings at once
SELECT upper(category) AS name, COUNT(*) FROM products GROUP BY name ORDER BY 2 DESC;
SELECT category, brand, SUM(sales) FROM products GROUP BY ROLLUP (category, brand);
SELECT category, brand, SUM(sales) FROM products GROUP BY category, CUBE (brand);

-- Conditions and an order inside of an aggregate
SELECT COUNT(*) FILTER (WHERE price > 100), string_agg(name, ', ' ORDER BY price) FROM products;
```

Every column of the select list, of HAVING and of ORDER BY has to be in GROUP BY or in an aggregate.
If the primary key of a table is in GROUP BY, all of its columns can be used. In `GROUP BY name`, a
column of the table comes before an alias; in `ORDER BY name`, the alias comes first.

`GROUPING SETS (a, (b, c), ())` groups by each of its lists, `ROLLUP (a, b)` by `(a, b)`, `a` and all rows, and
`CUBE (a, b)` by every part of the list. They can stand inside of each other, and with a comma between them each set
of one comes with each set of the other. `GROUP BY DISTINCT` leaves out sets that come twice. `GROUPING(a, b)` says
which keys a row has no value of its own for.

### Subqueries

```sql
-- Scalar subquery
SELECT (SELECT COUNT(*) FROM users) AS user_count;

-- IN subquery
SELECT * FROM users WHERE id IN (SELECT user_id FROM premium_members);

-- EXISTS subquery
SELECT * FROM users u WHERE EXISTS (SELECT 1 FROM posts WHERE user_id = u.id);

-- NOT EXISTS
SELECT * FROM users u WHERE NOT EXISTS (SELECT 1 FROM posts WHERE user_id = u.id);

-- Correlated subquery
SELECT username, (SELECT COUNT(*) FROM posts WHERE user_id = users.id) AS post_count
FROM users;
```

```sql
-- ANY: for at least one of the rows. ALL: for each of them, also if there is none
SELECT * FROM products WHERE price >= ALL (SELECT price FROM products);
SELECT * FROM users WHERE id = ANY (SELECT user_id FROM posts);  -- IN

-- Several columns
SELECT * FROM stock WHERE (shop, item) IN (SELECT shop, item FROM orders);

-- The rows as an array
SELECT username, ARRAY(SELECT title FROM posts WHERE user_id = users.id ORDER BY id) FROM users;
```

A subquery that stands for a value has one column and at most one row. More rows are an error
(`CardinalityViolation`, SQLSTATE 21000), and no row is NULL.

A subquery that reads no column of the query around it runs once, as in PostgreSQL, also if it calls `random()` or
`nextval()`. One that reads a column, such as `users.id` above, runs for each row, so an index on what it compares
with that column makes it much faster.

If the runs for the rows so far have cost more than reading its tables once, it runs one time for all rows, grouped by
that column, and each row finds its answer there. This is for one that compares the column with `=` and has an
aggregate, stands in EXISTS, or gives a column, also with ORDER BY and LIMIT 1. EXPLAIN shows it as it runs for one row.

`WHERE org_id = 7 AND id IN (SELECT user_id FROM posts WHERE ...)` does not need all rows of the subquery for a few
users. With an index on `posts.user_id`, each user looks for a post of its own. If the users so far have cost more than
reading all rows of the subquery, these are read once for the rest. This is for a subquery with one table that gives a
column.

### Whole Rows

The name of a table, or its alias, is a value too: its row, with all columns. `u.*` is the same inside a function and
beside an operator.

```sql
-- Each user with its posts as JSON
SELECT u.id, json_agg(p ORDER BY p.id) FILTER (WHERE p.id IS NOT NULL) AS posts
FROM users u LEFT JOIN posts p ON p.user_id = u.id
GROUP BY u.id;

-- A row as an object, with one key more
SELECT to_jsonb(u) || '{"kind": "user"}' FROM users u;

-- How many users have a post
SELECT count(p) FROM users u LEFT JOIN posts p ON p.user_id = u.id;

SELECT u FROM users u;                                   -- (1,ann)
SELECT * FROM users u WHERE u IS NOT NULL;               -- no column of it is NULL
SELECT DISTINCT u FROM users u;
```

- A column with that name comes first: in a table `tag` with a column `tag`, the name is the column.
- Where an outer join finds no row, the whole row is NULL, so `count(p)` leaves it out and `json_agg(p)` has a `null`
  for it. Without the FILTER above, a user without posts has `[null]`.
- `ROW(u.*, 1)` and `VALUES (u.*)` take the columns one by one.
- CHECK, generated columns and indexes take columns only, and not the row as a whole.

The name of a table or a view is the type of its rows, as if `CREATE TYPE` had made it with the columns that there are
now:

```sql
SELECT (3, 'eve')::users;
SELECT (r).name FROM (SELECT u AS r FROM users u) AS q;

CREATE FUNCTION full_name(u users) RETURNS TEXT LANGUAGE sql STABLE AS 'SELECT u.name || '' ('' || u.id || '')''';
SELECT full_name(u) FROM users u;                        -- ann (1)
SELECT u.full_name FROM users u;                         -- the same
```

- `u.full_name` calls the function if the table has no column with the name, and `(home).label` one that takes the
  composite type of `home`. The function takes nothing but the row, and gives one value. A view keeps such a call as
  `full_name(u.*)`, so a new column with the name changes nothing in it.

- `users[]` is an array of them, and `array_agg(u)` makes one. `unnest` gives a table again.
- A row of another table does not fit, even if its columns are the same. `ROW(u.*)::people` makes one that does.
- A column of a table, a field of a composite type and a domain cannot have such a type yet.
- The query of a view cannot need the type of the view's own rows, as with `CREATE OR REPLACE VIEW` and a function that
  takes them. PostgreSQL allows it.

### Hidden Columns

Each table has a few columns that `*` does not show:

| Column | Type | What it is |
|---|---|---|
| `ctid` | `tid` | The place of the row, such as `(0,1)`. An UPDATE does not change it |
| `tableoid` | `oid` | The number of the table. `tableoid::regclass` is its name |
| `xmin` | `xid` | The transaction that has written the row as it is now |
| `xmax` | `xid` | Not 0 in the RETURNING of an INSERT for a row that ON CONFLICT has changed |
| `cmin`, `cmax` | `cid` | The number of the statement in that transaction |

With `ctid`, an UPDATE or a DELETE can take a few rows at a time, also of a table without a key. The rows are found
by their places, without reading the table:

```sql
DELETE FROM events WHERE ctid IN (SELECT ctid FROM events WHERE kind = 'old' LIMIT 1000);

-- Of the rows that are the same, one stays.
DELETE FROM events a USING events b WHERE a.id = b.id AND a.ctid > b.ctid;
```

`xmin` is another one after each change of a row, so a program can see whether somebody else has changed what it has
read:

```sql
UPDATE accounts SET balance = 10 WHERE id = 1 AND xmin = 1234;
```

And `xmax = 0` tells the new rows from the changed ones:

```sql
INSERT INTO users (id, name) VALUES (1, 'Alice')
ON CONFLICT (id) DO UPDATE SET name = excluded.name
RETURNING id, xmax = 0 AS is_new;
```

A place is only good for the statement or the transaction that has read it. Another row can have it once its own is
deleted.

### Common Table Expressions (CTEs)

```text
WITH [RECURSIVE] cte_name [(column, ...)] AS [[NOT] MATERIALIZED] (
    { SELECT ... | INSERT ... | UPDATE ... | DELETE ... }
) [, ...]
{ SELECT ... | INSERT ... | UPDATE ... | DELETE ... | MERGE ... };
```

All queries that come after it can read it, also those in an expression. Its rows are made once, as far
as something reads them, and kept until the statement ends. If one place alone reads it, in a FROM, it is
the same as a subquery there, as in PostgreSQL: nothing is kept, and a condition on it can use an index.
With MATERIALIZED, the rows are kept in any case. With NOT MATERIALIZED, it is a subquery in each place that
reads it. Neither changes anything for a query that reads itself or changes rows, that calls a function such
as `random()` or one of your own, or that an expression reads. A query in parentheses can have a WITH of its
own, which only that query can read.

**Examples:**
```sql
-- Basic CTE
WITH active_users AS (
    SELECT * FROM users WHERE last_login > current_timestamp - INTERVAL '1 day'
)
SELECT * FROM active_users;

-- Multiple CTEs
WITH
    top_authors AS (
        SELECT user_id, COUNT(*) as count FROM posts GROUP BY user_id ORDER BY count DESC LIMIT 10
    ),
    recent_posts AS (
        SELECT * FROM posts WHERE created_at > current_timestamp - INTERVAL '1 week'
    )
SELECT a.user_id, u.username, a.count
FROM top_authors a
JOIN users u ON a.user_id = u.id;

-- In a subquery
WITH banned AS (SELECT user_id FROM reports GROUP BY user_id HAVING count(*) > 3)
SELECT * FROM posts WHERE user_id NOT IN (SELECT user_id FROM banned);

-- Recursive CTE
WITH RECURSIVE subordinates AS (
    SELECT id, name, manager_id FROM employees WHERE id = 1
    UNION ALL
    SELECT e.id, e.name, e.manager_id
    FROM employees e
    INNER JOIN subordinates s ON e.manager_id = s.id
)
SELECT * FROM subordinates;

-- The same for data with circles in it
WITH RECURSIVE reachable(id) AS (
    SELECT 1
    UNION ALL
    SELECT l.target FROM links l JOIN reachable r ON l.source = r.id
) CYCLE id SET is_cycle USING path
SELECT id, path FROM reachable WHERE NOT is_cycle;
```

The last SELECT of a recursive query runs again and again, and reads the rows that the run before
gave, until there are no new ones. UNION leaves out the rows that were there before, and UNION ALL
keeps them. The query can name itself only once, in the FROM of the last SELECT, and has no
aggregates, ORDER BY or LIMIT there. A LIMIT of the statement around it ends the recursion too. One
with more than a million rows fails with `RecursionTooLong`; see `Database.recursion_rows_max`.

`CYCLE columns SET mark [TO value DEFAULT value] [USING path]` marks a row whose columns were there
already on the way to it, and does not go on from there.

`SEARCH DEPTH FIRST BY columns SET column` makes a column to sort by, for the order of a tree that is
written line by line: first a row, then all that come from it, and then the next one. With `BREADTH`
in the place of `DEPTH`, the rows of one depth come before those of the next. It stands before CYCLE.

```sql
WITH RECURSIVE tree AS (
    SELECT id, name FROM employees WHERE manager_id IS NULL
    UNION ALL
    SELECT e.id, e.name FROM tree t JOIN employees e ON e.manager_id = t.id
) SEARCH DEPTH FIRST BY id SET place
SELECT id, name, cardinality(place) AS level FROM tree ORDER BY place;
```

With either of the two, the last SELECT has no DISTINCT, GROUP BY or window functions.

#### Changes in and behind WITH

INSERT, UPDATE, DELETE and MERGE can follow WITH and read its queries. A query of WITH can be one of them too. The rest
of the statement reads what its RETURNING gives.

**Examples:**
```sql
-- A change behind WITH
WITH quiet AS (SELECT id FROM users WHERE last_login < current_timestamp - INTERVAL '1 year')
UPDATE users SET status = 'inactive' WHERE id IN (SELECT id FROM quiet);

-- Move rows to another table
WITH old AS (DELETE FROM posts WHERE created_at < DATE '2020-01-01' RETURNING id, title)
INSERT INTO archived_posts (id, title) SELECT id, title FROM old;

-- Two tables at once
WITH new_user AS (INSERT INTO users (username) VALUES ('erin') RETURNING id)
INSERT INTO posts (user_id, title) SELECT id, 'Hello' FROM new_user RETURNING id, user_id;
```

- Each change runs once and to its end, also if nothing reads it or a LIMIT needs only some of its rows.
  An error in one part undoes all.
- All parts read the tables as they were before the statement. Only RETURNING tells one part what
  another has done.
- Do not change a row in two parts. One of them gets it, and the others leave it out.
- The number of rows that the statement reports is the one of the part behind WITH.
- Without RETURNING, a query of WITH has no rows, and reading it is an error.
- Such a WITH stands at the start of a statement or of the query of CREATE TABLE AS: not in a subquery, a
  view, the query of INSERT or COPY. A change cannot read itself.

### Set Operations

```text
SELECT ... UNION [ALL] SELECT ...;
SELECT ... INTERSECT [ALL] SELECT ...;
SELECT ... EXCEPT [ALL] SELECT ...;
```

Without ALL, no row comes twice. `UNION ALL` gives all rows of both. With `EXCEPT ALL`, each row of the
right side takes away one of the left side, and `INTERSECT ALL` gives a row as often as both sides have it.

**Examples:**
```sql
-- UNION (distinct)
SELECT username FROM users
UNION
SELECT username FROM archived_users;

-- UNION ALL (with duplicates)
SELECT email FROM users
UNION ALL
SELECT email FROM subscribers;

-- INTERSECT
SELECT username FROM premium_users
INTERSECT
SELECT username FROM active_users;

-- EXCEPT (difference)
SELECT username FROM all_users
EXCEPT
SELECT username FROM banned_users;

-- With an ORDER BY and a LIMIT for each part
(SELECT id, title FROM posts ORDER BY views DESC LIMIT 3)
UNION ALL
(SELECT id, title FROM posts ORDER BY created_at DESC LIMIT 3);
```

Both sides need as many columns, and a column gets one type from both: an INTEGER beside a NUMERIC
is a NUMERIC, and a text of the statement beside a DATE is read as a date. Types that have nothing in
common are an error. The same holds for the results of a CASE, the rows of VALUES, the elements of
`ARRAY[...]`, and the arguments of COALESCE, GREATEST and LEAST.

Several set operations go from left to right, and INTERSECT comes before the others. ORDER BY and
LIMIT behind the last query are for the whole result. ORDER BY takes names and numbers of columns
there, and no expressions. Parentheses change both: `a EXCEPT (b UNION c)`.

### Window Functions

```text
SELECT
    column,
    window_function() OVER {window_name | (
        [window_name]
        [PARTITION BY partition_expr]
        [ORDER BY order_expr]
        [frame_clause]
    )}
FROM table
[WINDOW window_name AS ([window_name] ...), ...];
```

**Window functions:**
- `ROW_NUMBER()` — Sequential row number within partition
- `RANK()` — Rank with gaps for ties
- `DENSE_RANK()` — Rank without gaps
- `LAG(expr, offset, default)` — Value from previous row
- `LEAD(expr, offset, default)` — Value from next row
- `FIRST_VALUE(expr)` — First value in window frame
- `LAST_VALUE(expr)` — Last value in window frame
- `NTH_VALUE(expr, n)` — Nth value in window frame
- `NTILE(n)`, `PERCENT_RANK()`, `CUME_DIST()` — Place of the row within its partition
- All aggregate functions, also with FILTER

**Frames:** `{ROWS | RANGE | GROUPS} BETWEEN start AND end`, where an end is `UNBOUNDED PRECEDING`,
`n PRECEDING`, `CURRENT ROW`, `n FOLLOWING` or `UNBOUNDED FOLLOWING`. `EXCLUDE CURRENT ROW`,
`EXCLUDE GROUP` or `EXCLUDE TIES` can follow. Without a frame, a window with ORDER BY has the rows
from the start of the partition to the current row and the ones that are equal to it.

The `n` of ROWS is a number of rows, and that of GROUPS one of groups of equal rows. That of RANGE is a distance from
the value of the row, and what follows ORDER BY is one expression then: `ORDER BY day RANGE '7 days' PRECEDING` has the
rows of a week, and `ORDER BY price RANGE BETWEEN 5 PRECEDING AND 5 FOLLOWING` those that cost about the same.

`OVER (w ROWS 1 PRECEDING)` begins with the window `w` of the WINDOW clause, and adds an ORDER BY if `w` has none, and
a frame. `OVER w` has all of `w`.

If the query has no ORDER BY, its rows come in the order of the last window. Nothing promises this, here or in
PostgreSQL, so write an ORDER BY if it matters.

**Examples:**
```sql
-- ROW_NUMBER
SELECT username, score, ROW_NUMBER() OVER (ORDER BY score DESC) as rank
FROM leaderboard;

-- PARTITION BY
SELECT category, product, sales,
       RANK() OVER (PARTITION BY category ORDER BY sales DESC) as rank
FROM products;

-- LAG/LEAD
SELECT date, price,
       price - LAG(price) OVER (ORDER BY date) as change
FROM stock_prices;

-- Moving average (frame spec)
SELECT date, value,
       AVG(value) OVER (ORDER BY date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) as moving_avg
FROM metrics;

-- The same by the calendar, if days are missing
SELECT date, value, AVG(value) OVER (ORDER BY date RANGE '6 days' PRECEDING) as moving_avg
FROM metrics;
```

### PREPARE and EXECUTE

```text
PREPARE name [(type, ...)] AS statement;
EXECUTE name [(argument, ...)];
DEALLOCATE [PREPARE] { name | ALL };
```

PREPARE gives a SELECT, VALUES, INSERT, UPDATE, DELETE or MERGE a name for the rest of the session. `$1`, `$2` and so on
in it are parameters, which get their values from EXECUTE:

```sql
PREPARE by_day (DATE, INTEGER) AS SELECT * FROM events WHERE day = $1 ORDER BY id LIMIT $2;
EXECUTE by_day('2026-12-29', 10);
CREATE TABLE today AS EXECUTE by_day(current_date, 100);
EXPLAIN EXECUTE by_day(current_date, 1);
DEALLOCATE by_day;
```

- A parameter without a type, or with the type `unknown`, gets the one that its place asks for, such as that of the
  column beside it.
- An argument can be computed, but not by a query. It becomes a value of the type as in an INSERT.
- Names are no part of a transaction: ROLLBACK does not take back a PREPARE. `DISCARD ALL` forgets all of them.
- If the statement gives other columns than before, because a table has changed, EXECUTE is an error with SQLSTATE
  `0A000`.
- The statements that a driver prepares have names in the same place, so EXECUTE and DEALLOCATE find them, and a driver
  finds those of PREPARE. `pg_prepared_statements` lists them.
- EXECUTE reads and plans the statement each time.

### Cursors

```sql
CREATE TABLE events (id INTEGER PRIMARY KEY, day DATE, done BOOLEAN);
BEGIN;
DECLARE open_events CURSOR FOR SELECT id, day FROM events WHERE NOT done ORDER BY id FOR UPDATE;
FETCH 100 FROM open_events;
UPDATE events SET done = true WHERE CURRENT OF open_events;
MOVE BACKWARD 10 FROM open_events;
CLOSE open_events;
COMMIT;
```

A program reads the rows of a query a few at a time, so neither it nor the server has to hold a large result in memory.
Drivers use cursors for that: `conn.cursor("name")` in psycopg, and `iterator()` in Django.

```text
DECLARE name [BINARY] [ASENSITIVE | INSENSITIVE] [[NO] SCROLL] CURSOR [{WITH | WITHOUT} HOLD] FOR query;
{FETCH | MOVE} [direction] [FROM | IN] name;
CLOSE {name | ALL};
```

| Direction | |
|---|---|
| none, `NEXT`, `FORWARD` | The next row |
| `n`, `FORWARD n` | The next `n` rows. `ALL` stands for all that are left |
| `PRIOR`, `BACKWARD` | The row before |
| `BACKWARD n`, a negative `n` | The `n` rows before, the nearest one first. `BACKWARD ALL` goes to the start |
| `FIRST`, `LAST`, `ABSOLUTE n` | The row with this number. A negative one counts from the end |
| `RELATIVE n` | The row `n` places further. `0` gives the row again that the cursor is on |

- The rows are those of the time of DECLARE, whatever this session or others change later.
- FETCH reads the next rows only when it needs them. The rows that it has read stay in memory if the cursor has SCROLL,
  so that it can go back to them, and never with NO SCROLL. Without either, they stay up to a size of 1 MB; after that
  the cursor can only go forward, and going back is an error with SQLSTATE 55000.
- MOVE goes the same way without giving the rows.
- DECLARE runs the whole query at once if that changes something, such as `nextval` does.
- A cursor ends with its transaction, or with a ROLLBACK to a savepoint that is older. One WITH HOLD can be declared
  outside a transaction and stays until CLOSE, `DISCARD ALL` or the end of the session. Until then the file keeps the
  pages that the cursor reads, so close it.
- `WHERE CURRENT OF name` in UPDATE and DELETE is the row that the cursor is on. Its query is one of a single table
  without GROUP BY, DISTINCT, aggregates and UNION, or has a FOR UPDATE for the table.
- `pg_cursors` lists the cursors of the session.
- A function can open a cursor and give its name to the program, see [Cursors in PL/pgSQL](#cursors-in-plpgsql).

---

## Transaction Control

### BEGIN

```text
{BEGIN [WORK | TRANSACTION] | START TRANSACTION} [mode [, ...]];
SET TRANSACTION mode [, ...];
SET SESSION CHARACTERISTICS AS TRANSACTION mode [, ...];

mode:
    ISOLATION LEVEL {READ UNCOMMITTED | READ COMMITTED | REPEATABLE READ | SERIALIZABLE}
    READ WRITE | READ ONLY
    [NOT] DEFERRABLE
```

A transaction that is READ ONLY refuses everything that changes something, with 25006. SET TRANSACTION is
for the open transaction and has to come before its first query. SET SESSION CHARACTERISTICS is for the
transactions after it. DEFERRABLE is kept and shown by `transaction_deferrable`, and changes nothing else: no
transaction waits when it begins.

**Examples:**
```sql
BEGIN;  -- Default isolation level
BEGIN ISOLATION LEVEL SERIALIZABLE;
BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ;
START TRANSACTION READ ONLY;
```

### SELECT ... FOR UPDATE

```sql
CREATE TABLE accounts (id INTEGER PRIMARY KEY, balance INTEGER);
INSERT INTO accounts VALUES (1, 100);
BEGIN;
SELECT balance FROM accounts WHERE id = 1 FOR UPDATE;
UPDATE accounts SET balance = 50 WHERE id = 1;
COMMIT;
```

In a transaction, `FOR UPDATE` and `FOR SHARE` keep the other sessions from changing anything until the
transaction ends, so that what the SELECT has read still holds at the UPDATE. The lock is on the whole
database and not on the rows. The others can read, and can also SELECT without these words.

If another transaction has the lock, the statement waits for it. After five seconds it fails, with
`NOWAIT` it fails at once, and with `SKIP LOCKED` it gives no rows. A query inside of a query can have
these words too. `SKIP LOCKED` waits there, and fails after five seconds.

### LOCK TABLE

```text
LOCK [TABLE] table_name [, ...] [IN mode MODE] [NOWAIT];
```

This gets the same lock before the first change, until the transaction ends. The modes
`ACCESS SHARE` and `ROW SHARE` let others change rows in PostgreSQL, so they get no lock here. With all others, and
without a mode, the other sessions can read and not write.

### Advisory Locks

```sql
SELECT pg_advisory_lock(72707369);
CREATE TABLE teams (id INTEGER PRIMARY KEY);
SELECT pg_advisory_unlock(72707369);
```

An advisory lock is on a number that means something only to the applications that use it. Migration tools take one,
so that two of them do not run at the same time. It keeps nobody from reading or changing anything.

| Function | |
|---|---|
| `pg_advisory_lock(key)` | Waits until no other session has the lock, and takes it |
| `pg_try_advisory_lock(key)` | Takes it if nobody else has it, and says whether it did |
| `pg_advisory_unlock(key)` | Gives it back. FALSE if the session did not have it |
| `pg_advisory_unlock_all()` | Gives back all of them |
| `pg_advisory_xact_lock(key)`, `pg_try_advisory_xact_lock(key)` | The same for a lock that ends with the transaction |

- `key` is a BIGINT, or two INTEGERs: `pg_advisory_lock(1, 2)`. `hashtext('name')` makes a number of a name, the same
  one as in PostgreSQL.
- Behind each `lock` and `unlock` but the last one can be `_shared`. Several sessions can have a shared lock.
- A session keeps a lock until it gives it back or ends, also after a ROLLBACK. If it has taken a lock twice, it has to
  give it back twice.
- Sessions that wait for each other in a circle would wait forever, so the last one gets an error (40P01), also if one
  of them has the lock and another one changes something.
  [`lock_timeout`](CONFIGURATION.md#settings-with-an-effect) limits the time.
- The locks are on the server that the client is connected to. Of [three servers](THREE_SERVERS.md), only the one that
  leads has them. When another one leads, they are gone, together with the connections.
- `pg_locks` shows the locks of all sessions, and who waits.

### LISTEN and NOTIFY

```sql
LISTEN jobs;
NOTIFY jobs, 'number 7 is new';
SELECT pg_notify('jobs', 'number 8 is new');
UNLISTEN jobs;
```

A session tells others that something has happened, so that they need not ask again and again. A queue of jobs wakes
its workers with it, and a trigger says which row is new. Channels are only names: nobody has to make them, and they
have nothing to do with tables of the same name. All sessions of the database that listen to a channel hear what comes
there, also the one that sends it.

| Statement or function | |
|---|---|
| `LISTEN channel` | The session hears of the channel from its commit on |
| `UNLISTEN channel`, `UNLISTEN *` | It does not any more. `DISCARD ALL` and the end of the session do the same |
| `NOTIFY channel [, 'text']` | Tells all who listen. The text can have up to 7999 bytes |
| `pg_notify(channel, text)` | The same with values that are computed. A name can have up to 63 bytes |
| `pg_listening_channels()` | The channels that the session listens to |
| `pg_notification_queue_usage()` | How full the queue is, from 0 to 1 |

- What a transaction sends comes with its COMMIT, and not at all if it is taken back. So whoever hears of a row finds
  it. Notifications come in the order of the commits.
- The same text for the same channel comes only once from a transaction.
- A session that is in a transaction hears nothing until that ends. What waits for it is in memory, up to 64 MB for all.
  When that is full, NOTIFY fails with SQLSTATE 54000, so do not leave a transaction open in a session that listens.
- A client of the server hears at once, also while it sends nothing. The drivers have functions for that, such as
  `conn.notifies()` of psycopg. The shell shows what has come after each statement. A program with the library calls
  `db.awaitNotification()`.
- Nobody keeps what was sent while a session was not there. After it has connected again, it looks at the tables.
- Of [three servers](THREE_SERVERS.md), only the one that leads takes LISTEN and NOTIFY.

A trigger that tells of each new row:

```sql
CREATE TABLE jobs (id INTEGER PRIMARY KEY, name TEXT);
CREATE FUNCTION tell_job() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    PERFORM pg_notify('jobs', row_to_json(NEW)::text);
    RETURN NULL;
END $$;
CREATE TRIGGER new_job AFTER INSERT ON jobs FOR EACH ROW EXECUTE FUNCTION tell_job();
```

### Stopping a Statement

```sql
SET statement_timeout = '30s';
SELECT pg_cancel_backend(3);
```

A statement stops within a moment when its client asks for that, as psql does it for Ctrl-C and as the drivers have a
function for it, when another session calls `pg_cancel_backend`, or when it has run for longer than
[`statement_timeout`](CONFIGURATION.md#settings-with-an-effect). It fails with SQLSTATE 57014, and nothing that it has
changed stays. The session goes on.

| Function | |
|---|---|
| `pg_cancel_backend(pid)` | Stops the statement of a session. FALSE and a warning if there is no such session |
| `pg_terminate_backend(pid [, timeout])` | Ends a session. Its open transaction is taken back. With a number of milliseconds, waits so long for the end, and says whether it has come |
| `pg_blocking_pids(pid)` | The sessions that a session waits for, as an array: for a lock, or to change something |
| `pg_sleep(seconds)`, `pg_sleep_for(interval)`, `pg_sleep_until(timestamptz)` | Do nothing for a time |

- `pid` is the number that `pg_backend_pid()` gives in that session.
- Also a statement that waits stops: for its turn to change something, or for an advisory lock.
- In PL/pgSQL, `EXCEPTION WHEN OTHERS` does not catch it, but `WHEN query_canceled` does.
- A COMMIT does not stop while it writes. Neither does the removal of the rows by TRUNCATE and DROP TABLE.
- [`idle_in_transaction_session_timeout`](CONFIGURATION.md#settings-with-an-effect) ends a session that leaves its
  transaction open, and `transaction_timeout` one whose transaction takes too long, as in PostgreSQL 17.

### COMMIT

```text
{COMMIT | END} [WORK | TRANSACTION] [AND [NO] CHAIN];
```

### ROLLBACK

```text
{ROLLBACK | ABORT} [WORK | TRANSACTION] [AND [NO] CHAIN];
```

With `AND CHAIN` the next transaction begins at once, with the modes of the one that ends.

Several statements that a client sends in one message, as `psql -c` does, are one transaction: if one of them fails,
those before it are taken back. A COMMIT among them keeps what is before it, and a BEGIN makes them a transaction that
goes on after the message.

### SAVEPOINT

```sql
SAVEPOINT savepoint_name;
RELEASE SAVEPOINT savepoint_name;
ROLLBACK TO SAVEPOINT savepoint_name;
```

**Example:**
```sql
BEGIN;
INSERT INTO users VALUES (1, 'alice');
SAVEPOINT sp1;
INSERT INTO users VALUES (2, 'bob');
ROLLBACK TO SAVEPOINT sp1;  -- Bob not inserted
COMMIT;  -- Only alice committed
```

### SET CONSTRAINTS

```text
SET CONSTRAINTS {ALL | name, ...} {DEFERRED | IMMEDIATE};
```

Says for the rest of the transaction when the keys and foreign keys that are `DEFERRABLE` are checked, and when
[constraint triggers](#triggers-that-wait) run: at its end, or after each statement. `IMMEDIATE` does at once what has
been put off, and is an error if a key is broken.

---

## Data Types

### Casts and Literals

Three ways to write the same cast, and a fourth one for a text:

```sql
SELECT CAST(views AS TEXT), views::TEXT, text(views) FROM posts;
SELECT CAST('2024-03-25' AS DATE), '2024-03-25'::DATE, DATE '2024-03-25';
```

`::` binds closer than any operator: `-'3'::INTEGER` is `-('3'::INTEGER)`. As a function, only `date`,
`timestamptz`, `text`, `int2`, `int4`, `int8`, `float4`, `float8`, `bool`, `bytea`, `uuid`, `inet`, `cidr`,
`json`, `jsonb`, `tsvector` and `tsquery` can stand there. An `INTERVAL` can have its units
[behind the text](#ways-to-write-them): `INTERVAL '3' DAY`.

| Literal | |
|---------|---|
| `'it''s'` | A text. A backslash is a backslash. It can go on in the next line, in quotes of its own |
| `E'one\ntwo'` | A text with escapes: `\b`, `\f`, `\n`, `\r`, `\t`, `\\`, `\'`, the bytes `\101` and `\x41`, and the characters `\u0041` and `\U0001F600` |
| `N'text'` | The same as `'text'` |
| `$$it's$$`, `$body$it's$body$` | A text in which each character stands for itself |
| `42`, `1_000_000`, `0x1F`, `0o17`, `0b101` | An INTEGER, or a BIGINT or a NUMERIC if it is too large for that |
| `1.5`, `.5`, `1e3` | A NUMERIC |
| `B'101'` | A [string of bits](#bit-strings) |
| `X'48656C'` | A BLOB. In PostgreSQL this is a string of bits |
| `TRUE`, `FALSE`, `NULL` | |

A name can have letters of all languages, digits, `_` and `$`. In quotes it can have anything: `"order"`.
Without quotes, the letters A to Z are small ones: `Users` and `USERS` are `users`, and `"Users"` is another
table. Columns are found in any letters, also with quotes.

The [schema](#create-schema) can stand before the name of a table, view, index, function or type: `public.users`,
`public.users.id`. The types and functions that are there from the start are in `pg_catalog`.

A result column without an alias has the name of the column or the function in it, also through a cast:
`count(*)::INTEGER` is `count`. A cast of something without a name has the one of the type, and the rest
is `?column?`.

### Numeric Types

| Type | Storage | Range | Description |
|------|---------|-------|-------------|
| `SMALLINT`, `INT2` | 2 bytes | -32768 to 32767 | A small whole number |
| `INTEGER`, `INT`, `INT4` | 4 bytes | -2147483648 to 2147483647 | A whole number |
| `BIGINT`, `INT8` | 8 bytes | -2^63 to 2^63-1 | A large whole number |
| `DOUBLE PRECISION`, `FLOAT`, `FLOAT8` | 8 bytes | IEEE 754 | 64-bit floating point, 17 digits |
| `REAL`, `FLOAT4` | 8 bytes | IEEE 754 | The same, under another name |
| `FLOAT(p)` | 8 bytes | IEEE 754 | A REAL for 1 to 24 bits, a DOUBLE PRECISION for 25 to 53 |
| `NUMERIC` | Variable | 131072 digits before the point, 16383 behind it | An exact decimal |
| `NUMERIC(p, s)` | Variable | `p` digits, `s` of them behind the point. 1000 at most | An exact decimal |
| `DECIMAL(p, s)` | Variable | Exact decimal | Alias for NUMERIC |

**Examples:**
```sql
CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    price NUMERIC(10, 2),  -- Up to 99999999.99
    discount REAL          -- Approximate
);
```

A number with a point or an exponent, such as `1.50` or `1e3`, is a NUMERIC with all of its digits:
`0.1 + 0.2` is `0.3`. Up to 38 digits are fast. More are as exact, and take longer: `NUMERIC(65, 30)`, which Prisma
makes for a `Decimal`, has the speed of a short number as long as its values are short.

`NUMERIC(3, 5)` has zeros behind its point, up to 0.00999, and `NUMERIC(3, -2)` is rounded to hundreds: 12345 becomes
12300. A NUMERIC can be `'NaN'`, `'Infinity'` and `'-Infinity'` too. As in PostgreSQL, NaN is equal to itself and larger
than all other numbers, so that it has a place in an index. A type with a precision takes NaN, but nothing infinite.

A REAL that becomes a NUMERIC has the 15 digits that are sure: `(0.1::REAL + 0.2::REAL)::NUMERIC` is 0.3.

A REAL of PostgreSQL has 4 bytes, and so 6 digits. Here it keeps all digits of a DOUBLE PRECISION: only the name of
the column is another one.

A whole number in a statement is an INTEGER if it fits, and else a BIGINT. A result has the larger type of what it
is made of, and is an error if it has no room there, as in `2147483647 + 1` and `price * quantity` of two INTEGERs.
`price::BIGINT * quantity` is a BIGINT. `sum` of a SMALLINT or an INTEGER is one too, and `sum` of a BIGINT a NUMERIC.

In a database that Silica 2.0 has made, the columns with the type INTEGER or SMALLINT are BIGINT now. That is
what they were: these types had 8 bytes too. `ALTER TABLE t ALTER COLUMN a TYPE INTEGER` makes one smaller.

### String Types

| Type | Description |
|------|-------------|
| `TEXT` | Variable-length UTF-8 string |
| `VARCHAR(n)`, `CHARACTER VARYING(n)` | A TEXT with `n` characters at most |
| `VARCHAR` | A TEXT |
| `CHAR(n)`, `CHARACTER(n)`, `NCHAR(n)` | `n` characters, with spaces at the end |
| `CHAR` | `CHAR(1)` |
| `BPCHAR` | A CHAR of any length |

**Examples:**
```sql
CREATE TABLE users (
    username VARCHAR(50),
    bio TEXT,
    country_code VARCHAR(2)  -- 'US', 'UK', etc.
);
```

A text that is longer than `n` characters is an error. Blanks at its end are cut off to fit.

The spaces at the end of a CHAR mean nothing: `'ab '::CHAR(5)` is equal to `'ab'` and has the length 2, also as a key.
Silica does not keep them. A client of the server gets a CHAR(5) with 5 characters, as from PostgreSQL. In the library
and in the shell it has only its own. `LIKE`, `concat` and the JSON functions do not see the spaces either, where
PostgreSQL gives them the 5 characters: `code LIKE '%b'` finds `'ab'` here. A VARCHAR is nearly always the better type.

### How a Value Gets the Type of Its Column

INSERT and UPDATE convert each value to the type of the column, by the rules of PostgreSQL. If that
is not possible, the statement fails and changes nothing.

```sql
CREATE TABLE t (id INTEGER, price NUMERIC(6, 2), day DATE, name VARCHAR(3));

INSERT INTO t VALUES ('1', 9.999, '2024-01-31', 'abc');  -- 1, 10.00, 2024-01-31, abc
INSERT INTO t (id) VALUES ('one');     -- error: invalid input syntax for type integer: "one"
INSERT INTO t (price) VALUES (12345);  -- error: numeric field overflow
INSERT INTO t (day) VALUES (5);        -- error: day is a date, and 5 an integer
```

A text in a statement also takes the type of what it is compared with: `day < '2024-02-01'` compares
dates. A comparison of two types without an order, such as `id = TRUE`, is an error. Use `CAST` for
other conversions; it fails if there is no result.

### Binary Types

| Type | Description |
|------|-------------|
| `BLOB` | Binary large object |
| `BYTEA` | Alias for BLOB |

### Boolean Type

| Type | Values |
|------|--------|
| `BOOLEAN`, `BOOL` | `TRUE`, `FALSE`, `NULL` |

### Date/Time Types

| Type | Storage | Range | Description |
|------|---------|-------|-------------|
| `DATE` | 4 bytes | 4714 BC to 5874897 | Calendar date |
| `TIME` | 8 bytes | 00:00:00 to 23:59:59.999999 | Time of day |
| `TIMESTAMP` | 8 bytes | 4714 BC to 294246 | Date and time, without a time zone |
| `TIMESTAMPTZ`, `TIMESTAMP WITH TIME ZONE` | 8 bytes | 4714 BC to 294246 | A moment, the same all over the world |
| `INTERVAL` | 16 bytes | -178000000 to 178000000 years | Time span |

`TIMESTAMPTZ` keeps a moment, and shows it in the [time zone of the session](#time-zones). A text can
say its zone, as `+09`, `+0930`, `+09:30`, `Z`, `Asia/Seoul` or `KST`. Without one, it is in the zone of
the session. `TIMESTAMP` passes over a zone in a text, as in PostgreSQL. There is no `TIME WITH TIME ZONE`.

A number says how many digits the seconds have, and the rest is rounded: `TIMESTAMP(3)`,
`TIMESTAMPTZ(0)`, `TIME(3)`, `INTERVAL(3)`. Without it there are six.

A year before the year 1 has BC behind the date, or behind the time: `0044-03-15 BC`,
`0044-03-15 10:00:00 BC`. There is no year 0.

`'infinity'` is a DATE, a TIMESTAMP or a TIMESTAMPTZ after all others, for what never ends, and `'-infinity'`
one before all others:

```sql
CREATE TABLE prices (item INTEGER, price NUMERIC, since DATE, until DATE DEFAULT 'infinity');
SELECT price FROM prices WHERE item = 1 AND current_date BETWEEN since AND until;
```

Whatever is added to them or taken away, they stay as they are. `isfinite` is false for them, and `extract` gives
NULL for fields such as the month and `Infinity` for the year. The difference between one of them and another time is an
error.

Some words are times too: `'now'`, `'today'`, `'tomorrow'` and `'yesterday'`, also with a time behind such as
`'tomorrow 09:00'`, and `'epoch'`, the begin of 1970. A DEFAULT, a CHECK or a view keeps the day when it was
written, as in PostgreSQL: `DEFAULT 'today'` is the same day for ever, and `DEFAULT current_date` a new one each day.

#### Ways to Write Them

A text can have a date, a time and an interval in all the ways that PostgreSQL knows. These are the most common ones:

| Text | |
|------|---|
| `1999-01-08`, `19990108`, `1999-Jan-08`, `January 8, 1999`, `8 Jan 1999`, `1999.008`, `J2451187` | January 8, 1999 |
| `1/8/1999`, `1-8-1999` | January 8, and August 1 after `SET DateStyle = 'DMY'` |
| `04:05`, `04:05:06.789`, `040506`, `4:05 PM`, `24:00`, `allballs` | A time. `allballs` is 00:00 |
| `1999-01-08 04:05:06`, `1999-01-08T04:05:06`, `Fri Jan 8 04:05:06 1999` | Both |
| `1 day 2 hours`, `1d 2h`, `1 02:00`, `26 hours`, `3 days ago`, `-3 days`, `1.5 weeks` | An interval |
| `1-2` | An interval of a year and two months |
| `P1Y2M3DT4H5M6S`, `P1W`, `P0001-02-03T04:05:06` | An interval of ISO 8601 |

The units behind an INTERVAL say what a number without one means, and which parts stay:

```sql
SELECT INTERVAL '3' DAY, INTERVAL '10:30' MINUTE TO SECOND, INTERVAL '1-2' YEAR TO MONTH;
SELECT '3 days 04:05:06'::INTERVAL DAY TO HOUR;          -- 3 days 04:00:00
CREATE TABLE shifts (length INTERVAL HOUR TO MINUTE);
```

#### Date and Interval Styles

`SET DateStyle` says how a session shows its dates and times, and how it reads one such as `1/8/1999`. Both parts can
be left out:

| `DateStyle` | A DATE | A TIMESTAMPTZ |
|-------------|--------|---------------|
| `ISO, MDY`, the default | `1999-01-08` | `1999-01-08 04:05:06+09` |
| `SQL, MDY`, or with `DMY` | `01/08/1999`, `08/01/1999` | `01/08/1999 04:05:06 KST`, `08/01/1999 04:05:06 KST` |
| `Postgres, MDY`, or with `DMY` | `01-08-1999`, `08-01-1999` | `Fri Jan 08 04:05:06 1999 KST`, `Fri 08 Jan 04:05:06 1999 KST` |
| `German` | `08.01.1999` | `08.01.1999 04:05:06 KST` |

| `IntervalStyle` | An INTERVAL |
|-----------------|-------------|
| `postgres`, the default | `1 year 2 mons 3 days 04:05:06` |
| `postgres_verbose` | `@ 1 year 2 mons 3 days 4 hours 5 mins 6 secs` |
| `sql_standard` | `+1-2 +3 +4:05:06` |
| `iso_8601` | `P1Y2M3DT4H5M6S` |

`SET bytea_output = 'escape'` shows a BYTEA with its letters and digits, as in `ab\000`, and not as `\x616200`.

These change what a client gets and what becomes a text in a statement: `day::text`, `'on ' || day`, `format`. A date
in JSON is always as in ISO 8601. What a table, a view or a dump keeps does not change with them, and neither does
`to_char`. An index and a generated column cannot have an expression that does, such as `(day::text)`:
`(to_char(at, 'YYYY-MM-DD'))` is one that they can have.

#### Time Zones

A session is in UTC until it says something else:

```sql
SET TIME ZONE 'Asia/Seoul';                              -- also: SET timezone = 'Asia/Seoul'
SELECT TIMESTAMPTZ '2024-03-25 05:30:00+00';             -- 2024-03-25 14:30:00+09
SELECT TIMESTAMPTZ '2024-03-25 05:30:00+00' AT TIME ZONE 'America/New_York';
                                                         -- 2024-03-25 01:30:00, a TIMESTAMP
SELECT TIMESTAMP '2024-03-25 01:30:00' AT TIME ZONE 'America/New_York';
                                                         -- 2024-03-25 14:30:00+09, a TIMESTAMPTZ
SET LOCAL TIME ZONE 'UTC';                               -- until the transaction ends
```

A program can also give `TimeZone` when it connects, as the driver for Java always does with the zone of
the computer. The zones are those of the tz database, which is a part of Silica: `pg_timezone_names` has
their names, and `pg_timezone_abbrevs` short ones such as `KST`, which a text and `AT TIME ZONE` can have
but not a session. `SET TIME ZONE 9` is nine hours ahead of UTC, and so is `+09` in a text. But
`SET TIME ZONE '+09'` and `AT TIME ZONE '+09'` are nine hours behind it. That is a rule of POSIX, and
PostgreSQL has it too.

The zone decides about `current_date`, the hours and days of `date_trunc`, `extract` and `to_char`, and
conversions between a TIMESTAMPTZ and a text, a DATE, a TIME or a TIMESTAMP. `+ INTERVAL '1 day'` is the
same time on the next day, also if the clocks change in between, and `+ INTERVAL '24 hours'` is not.

A DEFAULT, a CHECK, a view and the condition of an index keep the moment that a text such as
`'2024-01-01'` was in the session that made them. An index and a generated column cannot have an
expression with another value in another zone, such as `at::date`. `(at AT TIME ZONE 'Asia/Seoul')::date`
is one that they can have.

**Examples:**
```sql
CREATE TABLE events (
    event_date DATE,
    event_time TIME,
    created_at TIMESTAMPTZ DEFAULT now(),
    duration INTERVAL
);

INSERT INTO events VALUES (
    '2024-03-25',
    '14:30:00',
    '2024-03-25 14:30:00+09',
    INTERVAL '2 hours 30 minutes'
);
```

### Money Type

| Type | Storage | Description |
|------|---------|-------------|
| `MONEY` | 10 bytes | An amount with two decimals, up to about 92,233,720,368,547,758: `$1,234.50` |

```sql
CREATE TABLE plans (name TEXT, price MONEY);
INSERT INTO plans VALUES ('small', 9.5), ('large', '$1,250.00');
SELECT name, price * 12 AS year, price / '$9.50'::money AS times FROM plans ORDER BY price;
SELECT sum(price), sum(price)::numeric FROM plans;
```

- Integers and NUMERIC become MONEY by themselves, and MONEY becomes NUMERIC. Beside a MONEY in an operator they need a
  `CAST`: `price > 10::money`, or `price > '10'`.
- `*` and `/` take a number. A MONEY through another one is a REAL.
- It has the sign `$`, whatever `lc_monetary` says, and a comma before each three digits. A program that computes with the
  value in the text is better off with `NUMERIC(12, 2)`.

### Point Type

| Type | Storage | Description |
|------|---------|-------------|
| `POINT` | 18 bytes | A place in a plane with two numbers of the type `DOUBLE PRECISION`: `(1.5,-2)` |

```sql
CREATE TABLE places (name TEXT, at POINT);
INSERT INTO places VALUES ('library', '(1,2)'), ('station', point(4, 6));
SELECT name, at[0] AS x, at[1] AS y, at <-> '(0,0)' AS distance FROM places ORDER BY at <-> '(0,0)' LIMIT 1;
SELECT name FROM places WHERE at ~= '(4,6)';
```

- `a <-> b` is the distance. `a ~= b` says whether two are the same place, up to a millionth: there is no `=`, as in
  PostgreSQL. `+` and `-` move a point, `*` and `/` turn and stretch it, and `a << b` says whether `a` is left of `b`.
- PostgreSQL refuses `ORDER BY`, `DISTINCT` and `GROUP BY` of points. Here they go by the two numbers.
- An index with `USING gist` is taken and makes nothing faster. The other types of geometry, such as `BOX` and
  `POLYGON`, and a changed part (`SET at[0] = 1`) are errors.

### UUID Type

| Type | Storage | Description |
|------|---------|-------------|
| `UUID` | 16 bytes | RFC 4122 UUID |

**Example:**
```sql
CREATE TABLE sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id INTEGER,
    created_at TIMESTAMP DEFAULT current_timestamp
);
```

### Network Types

| Type | Storage | Description |
|------|---------|-------------|
| `INET` | 18 bytes | An address of IPv4 or IPv6, maybe with the bits of its network: `10.0.0.1`, `10.0.0.1/8`, `::1` |
| `CIDR` | 18 bytes | A network: `10.0.0.0/8`, `2001:db8::/32`. An address with bits behind the network is refused |

A CIDR is also an INET. They have the order of PostgreSQL: IPv4 first, and a network before what is in it.

| Operator | Description |
|----------|-------------|
| `a << b`, `a <<= b` | Whether `a` is in the network `b`, or is it |
| `a >> b`, `a >>= b` | Whether the network `a` has `b` in it, or is it |
| `a && b` | Whether one has the other in it |
| `a + 5`, `a - 5`, `a - b` | The address some numbers further, and how many are between two |
| `~a`, `a & b`, `a \| b` | The bits of the addresses |

| Function | Example |
|----------|---------|
| `host(a)` | `host('10.0.0.1/8')` → `10.0.0.1` |
| `abbrev(a)` | `abbrev('10.1.0.0/16'::cidr)` → `10.1/16` |
| `network(a)` | `network('192.168.1.5/24')` → `192.168.1.0/24` |
| `broadcast(a)` | `broadcast('192.168.1.5/24')` → `192.168.1.255/24` |
| `netmask(a)`, `hostmask(a)` | `netmask('192.168.1.5/24')` → `255.255.255.0` |
| `masklen(a)`, `set_masklen(a, bits)` | `masklen('192.168.1.5/24')` → 24 |
| `family(a)` | 4 or 6 |
| `inet_merge(a, b)` | The smallest network with both |
| `inet_same_family(a, b)` | Whether both are IPv4 or both IPv6 |
| `inet_client_addr()`, `inet_client_port()` | Where the client is. NULL in the shell |

| Type | Storage | Description |
|------|---------|-------------|
| `MACADDR` | 8 bytes | The address of a network card: `08:00:2b:01:02:03`, also as `08-00-2b-01-02-03`, `0800.2b01.0203` or `08002b010203` |
| `MACADDR8` | 10 bytes | The same with eight bytes. Six become eight with `ff:fe` in the middle |

`~a`, `a & b` and `a | b` are for their bytes, `trunc(a)` keeps the three of the maker, and `macaddr8_set7bit(a)` makes
the address one for IPv6.

```sql
CREATE TABLE visits (id INTEGER PRIMARY KEY, ip INET NOT NULL);
INSERT INTO visits VALUES (1, '192.168.1.5'), (2, '2001:db8::1');
SELECT id, host(ip) FROM visits WHERE ip << '192.168.0.0/16';
```

### Range Types

A range has all values between two ends, such as the time of a booking. A multirange has several ranges, in
order and with a gap between each two.

| Range | Multirange | Of |
|-------|------------|----|
| `INT4RANGE`, `INT8RANGE` | `INT4MULTIRANGE`, `INT8MULTIRANGE` | INTEGER, BIGINT |
| `NUMRANGE` | `NUMMULTIRANGE` | NUMERIC |
| `TSRANGE`, `TSTZRANGE` | `TSMULTIRANGE`, `TSTZMULTIRANGE` | TIMESTAMP, TIMESTAMPTZ |
| `DATERANGE` | `DATEMULTIRANGE` | DATE |

As a text, `[` and `]` say that the end belongs to the range, and `(` and `)` that it does not: `[1,5)` has 1, 2, 3
and 4. Without an end, as in `[2024-01-01,)`, it goes on for ever. `empty` has no value. Whole numbers and days have
one form, so `[1,4]` becomes `[1,5)`. A multirange is `{[1,3),[5,7)}`.

```sql
CREATE TABLE bookings (id INTEGER PRIMARY KEY, room INTEGER, during TSRANGE NOT NULL CHECK (NOT isempty(during)));
INSERT INTO bookings VALUES
  (1, 7, '[2024-03-01 10:00,2024-03-01 12:00)'),
  (2, 7, tsrange('2024-03-01 14:00', '2024-03-01 15:00'));
CREATE INDEX ON bookings USING gist (room, during);
SELECT id FROM bookings WHERE room = 7 AND during && tsrange('2024-03-01 11:30', '2024-03-01 13:00');
SELECT id, upper(during) - lower(during) AS length FROM bookings WHERE during @> '2024-03-01 14:30'::timestamp;
SELECT room, range_agg(during) FROM bookings GROUP BY room;
```

Each type is also a function that makes its ranges: `int4range(1, 5)`, `int4range(1, 5, '[]')` with both ends in
it, and `int4range(1, NULL)` without an upper one. `int4multirange(a, b, ...)` takes any number of ranges, and
`int4multirange(VARIADIC list)` those of an array.

| Operator | Description |
|----------|-------------|
| `a @> b`, `b <@ a` | Whether `a` has the value or all of the range `b` in it |
| `a && b` | Whether they have a value in common |
| `a << b`, `a >> b` | Whether all of `a` is before or after `b` |
| `a &< b`, `a &> b` | Whether `a` does not go further up, or further down, than `b` |
| `a -\|- b` | Whether one begins where the other ends |
| `a + b`, `a * b`, `a - b` | All of both, what both have, and what only `a` has. It is an error if two ranges give one with a gap: a multirange can have it |
| `=`, `<>`, `<`, `>`, `<=`, `>=` | By the lower ends, and then the upper ones. `empty` is the first |

| Function | Example |
|----------|---------|
| `lower(r)`, `upper(r)` | `upper(int4range(1, 5))` → 5. NULL if there is no such end |
| `isempty(r)` | `isempty(int4range(3, 3))` → true |
| `lower_inc(r)`, `upper_inc(r)` | Whether the end belongs to the range |
| `lower_inf(r)`, `upper_inf(r)` | Whether it has no such end |
| `range_merge(a, b)`, `range_merge(m)` | The smallest range with both, or with all of a multirange |
| `multirange(r)`, `unnest(m)` | A multirange of one range, and the ranges of one |
| `range_agg(r)`, `range_intersect_agg(r)` | Aggregates: all ranges as a multirange, and what all have in common |

An index [`USING gist`](#create-index-1) finds the ranges for `&&`, `@>`, `<@`, `<<`, `>>`, `&<`, `&>`, `-|-` and `=`
without reading the whole table. `r @> 'empty'` is true for all. `EXCLUDE` keeps the ranges of a column apart, see
[CREATE TABLE](#create-table). `CREATE TYPE ... AS RANGE` is missing.

### Bit Strings

| Type | Description |
|------|-------------|
| `BIT(n)` | Exactly `n` bits. `BIT` is `BIT(1)` |
| `BIT VARYING(n)`, `VARBIT(n)` | Up to `n` bits, or any number of them without `(n)` |

A value is written as `B'101'` or `'101'`, and `'xA5'` has four bits for each digit. A value of another length is an
error in a column, where a CAST cuts it at the end or adds zeros there:

```sql
SELECT B'10101'::BIT(3), B'1'::BIT(4);  -- 101 and 1000
```

| Operator | Description |
|----------|-------------|
| `a & b`, `a \| b`, `a # b` | And, or, and exclusive or of two values with the same length |
| `~a` | The other bits |
| `a << 2`, `a >> 2` | Moves the bits. The length stays, and zeros come in |
| `a \|\| b` | One behind the other |
| `=`, `<`, `>` and so on | The order of the bits from the left. Of two that begin alike, the shorter one is the lower one |

`length`, `bit_length`, `octet_length`, `bit_count`, `get_bit(a, n)`, `set_bit(a, n, new)` with bit 0 at the left,
`substring(a FROM 2 FOR 3)`, `position(b IN a)` and `overlay` take them, and so do the aggregates `bit_and`, `bit_or`
and `bit_xor`.

An INTEGER or a BIGINT becomes a BIT with its lowest bits, and a BIT becomes one of them. That reads the time of a UUID
of version 7, which has the milliseconds in its first 48 bits:

```sql
SELECT ('x' || left(replace('01941f29-7c00-7a9a-bd1b-000000000000', '-', ''), 12))::BIT(48)::BIGINT;
-- 1735689600000, the first moment of 2025
```

### JSON Types

| Type | Storage | Description |
|------|---------|-------------|
| `JSON` | The text as it was given | Keeps blanks, the order of the keys and doubled keys |
| `JSONB` | The text of its value | Has an order, can be compared and indexed |

A text that is no JSON is refused with `InvalidValue`. A JSONB has every key once, the last one that
was given, and its keys are in order: shorter ones first. Two JSONB are equal if their values are, so
`{"a": 1, "b": 2}` is equal to `{"b":2.0,"a":1}`. A JSONB can be in a `UNIQUE` or `PRIMARY KEY` column,
in `ORDER BY`, `GROUP BY` and `DISTINCT`. The order is that of PostgreSQL: null, strings, numbers, false,
true, arrays, objects.

There is no `=` for JSON. `CAST(j AS JSONB)` compares the values, `CAST(j AS TEXT)` the texts.

**Example:**
```sql
CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    profile JSONB
);

INSERT INTO users VALUES (1, '{"name": "Alice", "age": 30, "tags": ["developer"]}');
SELECT profile->>'name' FROM users WHERE id = 1;  -- 'Alice'
SELECT profile FROM users;  -- {"age": 30, "name": "Alice", "tags": ["developer"]}
SELECT CAST(profile->'age' AS INTEGER) + 1 FROM users;  -- 31
```

A part of a JSONB can also stand in brackets, and that way it can get a new value. The elements of an array begin at 0,
and -1 is the last one. What is missing on the way is made:

```sql
SELECT profile['tags'][0] FROM users;                      -- "developer"
SELECT id FROM users WHERE profile['name'] = '"Alice"';    -- a string has its quotes

UPDATE users SET profile['age'] = '31', profile['address']['city'] = '"Seoul"' WHERE id = 1;
```

### Array Types

```sql
column_name data_type[]
column_name data_type ARRAY
```

**Example:**
```sql
CREATE TABLE articles (
    id INTEGER PRIMARY KEY,
    tags TEXT[],
    scores INTEGER ARRAY
);

INSERT INTO articles VALUES (1, ARRAY['zig', 'database'], ARRAY[10, 20, 30]);
SELECT tags[1] FROM articles WHERE id = 1;  -- 'zig'
```

The first element has the number 1, and an element outside of the array is NULL. A part of an array can be read, and
can get new values:

```sql
SELECT scores[2:3], scores[:2], scores[2:] FROM articles;  -- {20,30}, {10,20}, {20,30}
SELECT (string_to_array('a,b,c', ','))[2:3];               -- {b,c}

UPDATE articles SET tags[1] = 'Zig' WHERE id = 1;
UPDATE articles SET scores[1:2] = '{5,6}', scores[4] = 7 WHERE id = 1;  -- {5,6,30,7}
```

An array grows if the place is behind its end, with NULL between. It always begins at 1, so the lower bounds that
PostgreSQL has, as in `'[0:1]={1,2}'`, are refused.

A list of lists that have the same length is an array with two dimensions, and there can be up to 6 of them. As in
PostgreSQL, the type does not say how many: `INTEGER[]`, `INTEGER[][]` and `INTEGER[3][3]` are the same type.

```sql
CREATE TABLE boards (id INTEGER PRIMARY KEY, cells INTEGER[][]);
INSERT INTO boards VALUES (1, '{{1,2,3},{4,5,6}}'), (2, ARRAY[[7,8,9],[1,2,3]]);

SELECT cells[2][1] FROM boards WHERE id = 1;         -- 4
SELECT cells[1:2][2:3] FROM boards WHERE id = 1;     -- {{2,3},{5,6}}
UPDATE boards SET cells[2][1] = 40 WHERE id = 1;
SELECT array_agg(ARRAY[id, id * 2]) FROM boards;     -- {{1,2},{2,4}}
```

`unnest`, `= ANY (array)`, `@>` and `&&` take the elements of all dimensions one after the other.

### Enum Types

`CREATE TYPE ... AS ENUM` makes a type whose values are one of its labels.

```sql
CREATE TYPE status AS ENUM ('open', 'running', 'done');
CREATE TABLE tasks (
    id INTEGER PRIMARY KEY,
    state status NOT NULL DEFAULT 'open',
    seen status[]
);

INSERT INTO tasks VALUES (1, 'running', '{open,running}'), (2, 'open', NULL);
SELECT id FROM tasks WHERE state < 'done' ORDER BY state DESC;  -- 1, 2
SELECT 'done'::status > 'open';  -- TRUE
ALTER TYPE status ADD VALUE 'failed' AFTER 'running';
SELECT enum_range(NULL::status);  -- {open,running,failed,done}
```

- The values have the order of the labels in the type, in comparisons, `ORDER BY`, `min` and `max`.
- A text of the statement beside such a value becomes one. If it is not one of the labels, that is an error,
  also when no row needs it. Spaces and the case of the letters count.
- An enum cannot be compared with a column of type TEXT or with another enum. `state::text` is the label as a text,
  and `name::status` or `status(name)` makes a value of a text. INSERT and UPDATE do that by themselves.
- Clients of the server get and send these values as texts.

### Composite Types

`CREATE TYPE ... AS (...)` makes a type whose values are rows with these fields.

```sql
CREATE TYPE place AS (lat DOUBLE PRECISION, lon DOUBLE PRECISION);
CREATE TYPE address AS (street TEXT, city TEXT, at place);
CREATE TABLE people (id INTEGER PRIMARY KEY, home address, others address[]);

INSERT INTO people VALUES
    (1, ROW('Main 1', 'Bern', ROW(46.9, 7.4)), NULL),
    (2, '("Side 2",Rome,)', ARRAY[ROW('a', 'Oslo', NULL)::address]);
INSERT INTO people (id, home.city) VALUES (3, 'Paris');

SELECT id, (home).city FROM people WHERE (home).at.lat > 40;    -- 1, Bern
SELECT (home).* FROM people WHERE id = 1;                       -- three columns
SELECT (others[1]).city FROM people WHERE id = 2;               -- Oslo
UPDATE people SET home.city = 'Roma', home.at.lat = 41.9 WHERE id = 2;
UPDATE people SET others[1].city = 'Bergen' WHERE id = 2;
CREATE INDEX people_city ON people (((home).city));

SELECT city FROM unnest(ARRAY[ROW('b', 'Lyon', NULL)::address]);
```

- A name before the point stands for a table, so a field of a column needs the parentheses: `(home).city`, or
  `(people.home).city`. The name of a column behind SET has none.
- `ROW(...)` and the text `'(a,b)'` become a value of the type in INSERT, UPDATE and beside `::`. A text with a comma,
  a parenthesis or a space at an end has quotes around it, and nothing at all is NULL.
- Two values are compared field by field, and can be in a UNIQUE or PRIMARY KEY, in `ORDER BY` and in `GROUP BY`.
- `home IS NULL` is true if all fields are NULL, and `home IS NOT NULL` if none is, as the SQL standard has it.
- A function can take and return values of the type. One that returns it, or `SETOF` it, has the fields as columns:
  `SELECT city FROM find_home(1)`. In PL/pgSQL a variable of the type has fields like a record: `h.city := 'Bern';`.
- A field cannot be of a domain yet.
- Each table is also the type of its rows, see [Whole Rows](#whole-rows).
- Clients of the server get and send these values as texts.

### Domains

`CREATE DOMAIN` gives a type with conditions a name. All columns with this type have them.

```sql
CREATE DOMAIN email AS VARCHAR(100) CHECK (VALUE LIKE '%_@_%');
CREATE DOMAIN quantity AS INTEGER DEFAULT 1 NOT NULL CONSTRAINT positive CHECK (VALUE > 0);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    contact email,
    amount quantity
);

INSERT INTO orders (id, contact) VALUES (1, 'kim@example.com') RETURNING amount;  -- 1
SELECT amount + 1, pg_typeof(amount) FROM orders;  -- 2, quantity
SELECT 5::quantity;  -- 5, and 0::quantity is an error
```

- INSERT, UPDATE, MERGE, COPY and a CAST check the conditions. The error of PostgreSQL has the name of the domain and
  of the condition: `value for domain quantity violates check constraint "positive"`.
- A column with a DEFAULT of its own does not take the one of the domain.
- In all other places, the values are those of the type behind the domain: operators, functions, and what clients of
  the server get. A domain of a domain has the conditions of both.
- There are no arrays of a domain (`email[]`), and no functions with a domain as a parameter or result. A domain can
  have an array for its type: `CREATE DOMAIN tags AS TEXT[]`.
- `WHERE id = 5::quantity` reads the whole table. `WHERE id = 5` uses the index of the column.

### Columns That Number the Rows

| Column | A row without a value for it | A value of its own |
|------|-------------|---|
| `INTEGER GENERATED ALWAYS AS IDENTITY` | The next number | An error |
| `INTEGER GENERATED BY DEFAULT AS IDENTITY` | The next number | Is taken, and the numbers go on as before |
| `SERIAL`, `BIGSERIAL`, `SMALLSERIAL` | The next number, also for NULL | Is taken, and the numbers go on behind it |

Each of these columns has a sequence, `users_id_seq` for the column `id` of `users`. An identity takes the options
of `CREATE SEQUENCE`, `ALTER TABLE` changes them, and `TRUNCATE users RESTART IDENTITY` begins again with the first
number. `INTEGER PRIMARY KEY AUTOINCREMENT` is the same as `SERIAL PRIMARY KEY`.

A SERIAL column differs from PostgreSQL in the last column of the table: there, the numbers do not go on behind a
value of its own, and NULL is an error.

**Example:**
```sql
CREATE TABLE users (
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,  -- 1, 2, 3, ...
    username TEXT
);

INSERT INTO users (username) VALUES ('alice') RETURNING id;  -- 1
ALTER TABLE users ALTER COLUMN id SET INCREMENT BY 10 RESTART WITH 100;
```

---

## Operators

### Precedence

From the operators that bind the tightest to those that bind the least, as in PostgreSQL. Operators
of one line go from left to right.

| Operators |
|-----------|
| `COLLATE` |
| `-` and `+` in front of a value |
| `^` |
| `*` `/` `%` |
| `+` `-` |
| all others, such as `\|\|` `&` `<<` `->` and `~`, also in front of a value: `@ -5 + 3` is 2 |
| `BETWEEN` `IN` `LIKE` `ILIKE` `SIMILAR TO` |
| `=` `<>` `<` `>` `<=` `>=` |
| `IS NULL` `IS TRUE` `IS DISTINCT FROM` `IS JSON` |
| `NOT` |
| `AND` |
| `OR` |

### Comparison Operators

| Operator | Description |
|----------|-------------|
| `=` | Equal |
| `<>`, `!=` | Not equal |
| `<` | Less than |
| `<=` | Less than or equal |
| `>` | Greater than |
| `>=` | Greater than or equal |
| `BETWEEN a AND b` | Range (inclusive) |
| `BETWEEN SYMMETRIC a AND b` | The same if `b` is the smaller one |
| `IN (values)` | Value in list |
| `NOT IN (values)` | Value not in list |
| `IS NULL` | Is NULL |
| `IS NOT NULL` | Is not NULL |
| `IS TRUE`, `IS FALSE`, `IS UNKNOWN` | Whether a BOOLEAN is that. UNKNOWN is NULL |
| `IS NOT TRUE`, `IS NOT FALSE`, `IS NOT UNKNOWN` | The opposite, which is never NULL |
| `IS DISTINCT FROM` | Not equal, and NULL is equal to NULL |
| `LIKE pattern` | The whole text fits: `%` is any text, `_` is one character |
| `ILIKE pattern` | The same, and A is equal to a |
| `SIMILAR TO pattern` | The same with `\|`, `*`, `+`, `?`, `{2,3}`, `(...)` and `[a-z]` |
| `~ pattern`, `~* pattern` | A part of the text matches a regular expression, with any case for `~*` |
| `NOT LIKE`, `NOT SIMILAR TO`, `!~`, `!~*` | The opposite |
| `= ANY (list)`, `<> ALL (list)` | Whether the comparison is true for one element of an array, or for each of them |
| `LIKE ANY (list)`, `~ ALL (list)` | The same for `LIKE`, `ILIKE`, `NOT LIKE` and regular expressions |

A backslash takes the meaning from the character behind it: `LIKE '10\%'` finds `10%` only. `ESCAPE`
names another character for that: `LIKE '10!%' ESCAPE '!'`. Patterns are for texts. `id LIKE '1%'` with
an INTEGER is an error; use `CAST(id AS TEXT)`.

`list` is an array, or a query with one column: `name ILIKE ANY (ARRAY['%kim%', '%lee%'])`. `SOME` is another
word for ANY. `~~` is LIKE, `~~*` ILIKE, and `!~~` and `!~~*` are the opposite: a dump of PostgreSQL has these.

### Logical Operators

| Operator | Description |
|----------|-------------|
| `AND` | Logical AND |
| `OR` | Logical OR |
| `NOT` | Logical NOT |

A condition is a BOOLEAN, here and behind WHERE, ON, HAVING, WHEN, FILTER and CHECK. `WHERE id = 1 OR 2`
is an error; write `WHERE id = 1 OR id = 2`. The right side of AND and OR counts only if the left one does
not settle it, so `x <> 0 AND 10 / x > 2` is safe.

### Arithmetic Operators

| Operator | Description |
|----------|-------------|
| `+` | Addition |
| `-` | Subtraction |
| `*` | Multiplication |
| `/` | Division |
| `%` | Remainder, with the sign of the left side |
| `^` | Power, as a REAL: `2 ^ 3 ^ 2` is 64 |

They take the types that they take in PostgreSQL. Two types without an operator, a result that its
type cannot hold and a division by zero are errors.

| Operands | Result |
|----------|--------|
| SMALLINT, INTEGER or BIGINT, both | The larger of both types: `7 / 2` is 3 |
| One of these or NUMERIC, NUMERIC | NUMERIC: `7 / 2.0` is 3.5000000000000000 |
| REAL and a number | REAL, no `%` |
| DATE − DATE | INTEGER, the days |
| DATE ± INTEGER | DATE |
| DATE or TIMESTAMP ± INTERVAL or TIME | TIMESTAMP |
| TIMESTAMPTZ ± INTERVAL or TIME | TIMESTAMPTZ |
| TIMESTAMP or TIMESTAMPTZ − one of them or DATE | INTERVAL |
| TIME ± INTERVAL | TIME |
| TIME − TIME, INTERVAL ± INTERVAL | INTERVAL |
| INTERVAL or TIME `*` or `/` a number | INTERVAL |

A text in the statement takes the type that fits: `ts + '1 day'` adds an interval, and `'5' + 1` is 6.
A TEXT column does not: `CAST(name AS INTEGER) + 1`.

| Operator | Description |
|----------|-------------|
| `&`, `\|`, `#` | And, or, and exclusive or of the bits of two whole numbers: `5 # 3` is 6 |
| `~` | The other bits: `~5` is -6 |
| `<<`, `>>` | Move the bits: `1 << 4` is 16 |
| `@` | Absolute value: `@ -5` is 5 |
| `\|/`, `\|\|/` | Square and cube root, as a REAL: `\|/ 25` is 5 |

### String Operators

| Operator | Description |
|----------|-------------|
| `||` | Concatenation |
| `^@` | Whether the text begins with the other one, as `starts_with` |

One side has to be a text. The other can have any type but an array. Two BLOBs give a BLOB.

**Example:**
```sql
SELECT 'Hello' || ' ' || 'World';  -- 'Hello World'
SELECT 'day ' || 5;                -- 'day 5'
```

Texts have the order of their bytes, which is the one of `COLLATE "C"`. This is the only collation, so
`name COLLATE "C"` is the same as `name`.

### JSON Operators

| Operator | Description |
|----------|-------------|
| `->` | The field with this name, or the element with this number: 0 is the first, -1 the last one |
| `->>` | The same as text: a string without its quotes, and `NULL` for null |
| `#>`, `#>>` | The part at a path, such as `'{tags,0}'` |
| `@>`, `<@` | Contains, is contained (JSONB only) |
| `?` | Is there such a key, or such a string in an array (JSONB only) |
| `?\|`, `?&` | Is there one of these keys, are there all of them (JSONB only) |
| `\|\|` | Joins two objects or arrays (JSONB only). For a key in both, the right value counts |
| `-` | Without a key, without the keys of an array, or without an element (JSONB only) |
| `#-` | Without the part at a path (JSONB only) |
| `@?` | Does a [JSONPATH](#jsonpath) lead to something (JSONB only) |
| `@@` | Is the condition of a [JSONPATH](#jsonpath) true (JSONB only) |

A part that is not there is `NULL`. `?` stands for a parameter where a value can be, and for the
operator after a value.

**Examples:**
```sql
SELECT CAST('{"a": {"b": "c"}}' AS JSONB) -> 'a';          -- {"b": "c"}
SELECT CAST('{"a": {"b": "c"}}' AS JSONB) -> 'a' ->> 'b';  -- 'c'
SELECT CAST('{"a": [1,2,3]}' AS JSONB) @> '{"a": [1]}';    -- true
SELECT CAST('{"a": 1, "b": 2}' AS JSONB) ? 'a';            -- true
SELECT CAST('{"a": 1}' AS JSONB) || CAST('{"b": 2}' AS JSONB);  -- {"a": 1, "b": 2}
SELECT CAST('{"a": 1, "b": 2}' AS JSONB) - 'a';            -- {"b": 2}
```

### Array Operators

| Operator | Description |
|----------|-------------|
| `||` | Concatenation of two arrays, or of an array and an element. `{{1,2}}` and `{3,4}` are `{{1,2},{3,4}}` |
| `@>` | Contains all elements of the other array |
| `<@` | The other way around |
| `&&` | Has an element of the other array |
| `=`, `<>`, `<`, `>`, `<=`, `>=` | Element by element. A NULL inside is equal to another NULL |

### Full-Text Search Operators

| Operator | Description |
|----------|-------------|
| `@@` | Whether a document has what a query asks for. A TEXT on the left side is a document too, and one on the right side asks for all of its words |
| `\|\|` | Two documents one behind the other, or a query that asks for one of two |
| `&&` | A query that asks for both of two |
| `!!` | A query that asks for documents without what another one asks for |
| `<->` | A query that asks for the second one right behind the first one |

See [Full-Text Search](#full-text-search).

---

## Built-in Functions

### String Functions

Lengths and positions count characters, from 1. An argument of another type is an error, except in
`concat`, `concat_ws`, `format` and `quote_literal`, which show values of all types.

| Function | Description | Example |
|----------|-------------|---------|
| `length(str)` | Number of characters | `length('가나다')` → 3 |
| `octet_length(str)` | Number of bytes | `octet_length('가나다')` → 9 |
| `lower(str)`, `upper(str)` | Change the case of the letters | `upper('été')` → 'ÉTÉ' |
| `initcap(str)` | Capitalize each word | `initcap('hello world')` → 'Hello World' |
| `trim(str, chars)` | Remove characters (spaces) on both sides, also as `trim(BOTH chars FROM str)` with BOTH, LEADING or TRAILING | `trim('xaxx', 'x')` → 'a' |
| `ltrim(str, chars)` | Remove characters on the left | `ltrim('  hello')` → 'hello' |
| `rtrim(str, chars)` | Remove characters on the right | `rtrim('hello  ')` → 'hello' |
| `lpad(str, n, fill)` | Make n characters long on the left | `lpad('7', 3, '0')` → '007' |
| `rpad(str, n, fill)` | Make n characters long on the right | `rpad('a', 3, '.')` → 'a..' |
| `left(str, n)` | First n characters, or all but the last -n | `left('hello', -1)` → 'hell' |
| `right(str, n)` | Last n characters, or all but the first -n | `right('hello', 2)` → 'lo' |
| `substring(str, start, len)` | A part, also as `substr` and as `substring(str FROM start FOR len)` | `substring('hello', 2, 3)` → 'ell' |
| `substring(str FROM pattern)` | The part that a regular expression matches, or the first `(...)` of it | `substring('id=42' FROM '\d+')` → '42' |
| `substring(str SIMILAR pattern ESCAPE '#')` | The part between two `#"` of a pattern of `SIMILAR TO` | `substring('id=42;' SIMILAR '%=#"[0-9]+#";%' ESCAPE '#')` → '42' |
| `overlay(str, new, start, len)` | Replace a part, also as `overlay(str PLACING new FROM start FOR len)` | `overlay('hello', 'ipp', 3, 2)` → 'heippo' |
| `strpos(str, part)` | Position of a part, or 0, also as `position(part IN str)` | `strpos('hello', 'll')` → 3 |
| `starts_with(str, prefix)` | Check prefix | `starts_with('hello', 'he')` → true |
| `replace(str, from, to)` | Replace all of a part | `replace('hello', 'l', 'r')` → 'herro' |
| `translate(str, from, to)` | Replace characters | `translate('hello', 'el', 'ip')` → 'hippo' |
| `repeat(str, n)`, `reverse(str)` | Repeat, turn around | `reverse('abc')` → 'cba' |
| `split_part(str, delim, n)` | Nth part, from the end if negative | `split_part('a-b', '-', -1)` → 'b' |
| `concat(value1, ...)` | Join, without NULLs | `concat('a', 1, NULL)` → 'a1' |
| `concat_ws(sep, value1, ...)` | Join with a separator | `concat_ws(',', 'a', 2)` → 'a,2' |
| `format(template, value1, ...)` | Put values in for `%s`, `%I`, `%L` | `format('%s!', 'hi')` → 'hi!' |
| `concat(VARIADIC list)` | The values of an array, for each function that takes any number of values | `concat_ws(',', VARIADIC ARRAY[1, 2])` → '1,2' |
| `quote_ident(str)` | A name with quotes if it needs them | `quote_ident('My t')` → "My t" |
| `parse_ident(name [, strict])` | The parts of a name with points. What is behind the name is an error, unless `strict` is false | `parse_ident('App."Users"')` → {app,Users} |
| `quote_literal(value)` | A literal with quotes | `quote_literal(5)` → '5' with the quotes |
| `ascii(str)`, `chr(n)` | Code of a character and back | `chr(44032)` → '가' |
| `unistr(str)` | With characters for their numbers: `\0041`, `\+000041`, `\u0041` or `\U00000041` | `unistr('d\0061t')` → 'dat' |
| `to_hex(n)`, `md5(str)` | Hexadecimal, MD5 checksum | `to_hex(255)` → 'ff' |
| `convert_to(str, encoding)`, `convert_from(blob, encoding)`, `convert(blob, from, to)` | A text as the bytes of an encoding, `UTF8` or `LATIN1`, and back | `convert_to('é', 'LATIN1')` → x'e9' |
| `hashtext(str)`, `hashtextextended(str, seed)` | A number for a text, an INTEGER or a BIGINT, as in PostgreSQL | `hashtext('abc')` → -785388649 |
| `sha224(blob)`, `sha256(blob)`, `sha384(blob)`, `sha512(blob)` | Checksum of bytes, a BLOB | `encode(sha256('abc'), 'hex')` |
| `bit_length(value)`, `bit_count(blob)` | Number of bits, and of those that are 1 | `bit_count(x'0f')` → 4 |
| `get_byte(blob, n)`, `set_byte(blob, n, new)` | Byte `n`, counted from 0 | `get_byte(x'01ff', 1)` → 255 |
| `get_bit(blob, n)`, `set_bit(blob, n, new)` | Bit `n`, from the lowest one of the first byte | `get_bit(x'0f', 0)` → 1 |
| `encode(blob, format)` | As `hex`, `base64` or `escape` | `encode(x'01ff', 'hex')` → '01ff' |
| `decode(str, format)` | A BLOB from such a text | `decode('01ff', 'hex')` → x'01ff' |

### Regular Expressions

| Function | Description | Example |
|----------|-------------|---------|
| `regexp_like(str, pattern [, flags])` | Whether a part matches | `regexp_like('Hello', '^h', 'i')` → true |
| `regexp_split_to_array(str, pattern [, flags])` | The parts between the matches | `regexp_split_to_array('a1b22c', '\d+')` → {a,b,c} |
| `regexp_match(str, pattern [, flags])` | What the groups of the first match have, or the match | `regexp_match('a=1', '(\w)=(\d)')` → {a,1} |
| `regexp_replace(str, pattern, new [, flags])` | New text for the first match, or for all with `g` | `regexp_replace('hello', 'l', 'L', 'g')` → 'heLLo' |
| `regexp_replace(str, pattern, new, start [, n [, flags]])` | New text for match `n`, or for all if it is 0 | `regexp_replace('aaa', 'a', 'b', 1, 2)` → 'aba' |
| `regexp_count(str, pattern [, start [, flags]])` | How many matches there are | `regexp_count('banana', 'an')` → 2 |
| `regexp_substr(str, pattern [, start [, n [, flags [, group]]]])` | Match `n`, or what a group of it has | `regexp_substr('a1b2', '\d', 1, 2)` → '2' |
| `regexp_instr(str, pattern [, start [, n [, end [, flags [, group]]]]])` | Where match `n` begins, or the place behind it if `end` is 1 | `regexp_instr('a1b2', '\d')` → 2 |

Expressions have the syntax and the rules of PostgreSQL's advanced regular expressions:

- `.` `[a-z]` `[^a-z]` `[[:alpha:]]` `\d` `\s` `\w` `\D` `\S` `\W`, `*` `+` `?` `{2}` `{2,}` `{2,3}`, the same with a
  `?` behind them for the shortest match, `a|b`, `(...)`, `(?:...)`, `^` `$` `\A` `\Z`, `\m` `\M` `\y` for the
  start, the end and both edges of a word, and `(?=...)` `(?!...)` `(?<=...)` `(?<!...)`.
- Of the matches that begin first, the longest one counts, also for `a|ab`. If the first quantifier is
  like `*?`, the shortest one counts.
- The flags are `i` for any case, `n` for lines (`.` stops at a newline, `^` and `$` match at each
  line), `x` for blanks and comments in the expression, and `q` for a text without special
  characters. `(?i)` at the start does the same.
- In a new text, `\1` is what the first group matched and `\&` the whole match.
- An expression that is not valid is an error. So is `\1` in an expression, which is not supported.
  A search always takes a time in proportion to the length of the text.
- With `i`, a letter fits its small and its capital form, as `lower` and `upper` give them.

### Math Functions

`abs`, `ceil`, `floor`, `mod`, `div`, `gcd`, `lcm`, `round`, `sign` and `trunc` are exact for a NUMERIC.
So are `sqrt`, `exp`, `ln`, `log` and `power`, up to the last digit that they give: at least 16 digits, and as many
decimals as the number has. For whole numbers and a REAL, they give a REAL, as the functions of an angle always do:
`sqrt(2)` is 1.4142135623730951, and `sqrt(2.000000000000000000000)` is 1.414213562373095048802. An argument without
a result, such as in `ln(0)` or `sqrt(-1)`, is an error.

| Function | Description | Example |
|----------|-------------|---------|
| `abs(x)` | Absolute value | `abs(-5)` → 5 |
| `ceil(x)` | Ceiling | `ceil(4.2)` → 5 |
| `floor(x)` | Floor | `floor(4.8)` → 4 |
| `round(x, digits)` | Round | `round(3.14159, 2)` → 3.14, `round(2.5)` → 3 |
| `trunc(x)` | Truncate | `trunc(4.8)` → 4 |
| `width_bucket(x, low, high, n)`, `width_bucket(x, limits)` | Which of n equal parts x is in, 0 if it is below them and n + 1 above. Or how many of the sorted limits x is not below | `width_bucket(5, ARRAY[1,3,9])` → 2 |
| `mod(x, y)` | Remainder, as `%` | `mod(10, 3)` → 1 |
| `div(x, y)` | How often y fits in x, a NUMERIC | `div(9, 4)` → 2 |
| `gcd(x, y)`, `lcm(x, y)` | Greatest common divisor, least common multiple | `gcd(12, 18)` → 6 |
| `factorial(n)` | A NUMERIC, up to 32177 | `factorial(5)` → 120 |
| `power(x, y)` | Exponentiation | `power(2, 3)` → 8 |
| `sqrt(x)`, `cbrt(x)` | Square root, cube root | `sqrt(16)` → 4 |
| `log(x)`, `log10(x)` | Base-10 logarithm | `log(100)` → 2 |
| `log(base, x)` | Logarithm to another base, a NUMERIC | `log(2, 64)` → 6.0000000000000000 |
| `ln(x)` | Natural logarithm | `ln(2.71828)` → 1 |
| `exp(x)` | e^x | `exp(1)` → 2.71828 |
| `pi()` | Pi constant | `pi()` → 3.14159... |
| `sind(x)`, `cosd(x)`, `tand(x)`, `cotd(x)` | Of an angle in degrees, without the error of radians | `sind(30)` → 0.5 |
| `asind(x)`, `acosd(x)`, `atand(x)`, `atan2d(y, x)` | The angle in degrees | `atan2d(1, -1)` → 135 |
| `sinh(x)`, `cosh(x)`, `tanh(x)`, `asinh(x)`, `acosh(x)`, `atanh(x)` | Hyperbolic functions | `cosh(0)` → 1 |
| `scale(x)`, `min_scale(x)` | How many decimals x has, and how many it needs | `scale(1.50)` → 2 |
| `trim_scale(x)` | Without zeros at the end | `trim_scale(1.50)` → 1.5 |
| `erf(x)`, `erfc(x)` | The error function, and 1 without it | `erf(1)` → 0.8427007929497149 |
| `random()` | Random [0, 1) | `random()` → 0.73829... |
| `random_normal(mean, stddev)` | Random, with a normal distribution. 0 and 1 if left out | `random_normal(170, 10)` → 163.2... |
| `setseed(x)` | `random()` and `random_normal()` of this session go on from here. `x` is from -1 to 1 | `setseed(0.5)` |
| `greatest(x, y, ...)` | Maximum | `greatest(1, 5, 3)` → 5 |
| `least(x, y, ...)` | Minimum | `least(1, 5, 3)` → 1 |

### Date/Time Functions

A field is one of `microseconds`, `milliseconds`, `second`, `minute`, `hour`, `day`, `week`, `month`,
`quarter`, `year`, `decade`, `century` and `millennium`. `date_part` and `extract` also have `dow`
(0 is Sunday), `isodow` (7 is Sunday), `doy`, `isoyear`, `julian` and `epoch`. Weeks are those of
ISO 8601. `date_trunc` and `generate_series` give a TIMESTAMP for a TIMESTAMP, and a TIMESTAMPTZ for a
TIMESTAMPTZ and a DATE.

| Function | Description | Example |
|----------|-------------|---------|
| `now()`, `current_timestamp`, `transaction_timestamp()` | When the transaction began, as a TIMESTAMPTZ | `now()` → 2024-03-25 14:30:00.123456+00 |
| `localtimestamp` | The same as a TIMESTAMP | `localtimestamp` → 2024-03-25 14:30:00.123456 |
| `current_timestamp(digits)` | With so many digits of the second. Also `localtimestamp(3)` | `current_timestamp(0)` → 2024-03-25 14:30:00+00 |
| `current_date`, `current_time` | The parts of it | `current_date` → 2024-03-25 |
| `statement_timestamp()` | When the statement began | |
| `clock_timestamp()` | The time now | Changes within a statement |
| `(a, b) OVERLAPS (c, d)` | Whether two spans of time have a moment in common. The second value is the other end or an INTERVAL, and the last moment does not belong to the span | `(DATE '2024-01-01', DATE '2024-02-01') OVERLAPS (DATE '2024-01-31', INTERVAL '1 week')` → true |
| `date_trunc(field, time, zone)` | Cut off what is smaller, for a TIMESTAMPTZ also in another zone | `date_trunc('week', now())` |
| `date_part(field, time)` | A field as a REAL | `date_part('year', now())` → 2024 |
| `extract(field FROM time)` | A field as a NUMERIC | `extract(YEAR FROM now())` → 2024 |
| `age(time1, time2)` | Years, months and days between | `age(make_date(2024, 3, 31), make_date(2024, 2, 29))` → 1 mon 2 days |
| `age(time)` | The same from today | `age(birthday)` |
| `make_date(y, m, d)` | A DATE | `make_date(2024, 3, 25)` |
| `make_time(h, min, s)` | A TIME | `make_time(14, 30, 0.5)` |
| `make_timestamp(y,m,d,h,min,s)` | A TIMESTAMP | `make_timestamp(2024,3,25,14,30,0)` |
| `make_timestamptz(y,m,d,h,min,s,zone)` | A TIMESTAMPTZ. Without a zone, in the one of the session | `make_timestamptz(2024,3,25,14,30,0,'Asia/Seoul')` |
| `time AT TIME ZONE zone`, `timezone(zone, time)` | What clocks show in the zone at a TIMESTAMPTZ, or the moment when they show a TIMESTAMP | `now() AT TIME ZONE 'Asia/Seoul'` |
| `make_interval(years, months, weeks, days, hours, mins, secs)` | An INTERVAL. Each part can be left out or have its name | `make_interval(days => 3)` → 3 days |
| `date_add(time, interval, zone)`, `date_subtract(time, interval, zone)` | A TIMESTAMPTZ later or earlier, in the zone or that of the session | `date_add(now(), '1 month')` |
| `date_bin(interval, time, origin)` | Begin of the part of time, counted from the origin | `date_bin('15 minutes', at, '2024-01-01')` |
| `justify_days(interval)`, `justify_hours(interval)` | 30 days as a month, 24 hours as a day | `justify_days('35 days')` → 1 mon 5 days |
| `justify_interval(interval)` | Both, with one sign for all parts | `justify_interval('1 mon -1 hour')` → 29 days 23:00:00 |
| `isfinite(time)` | False for `infinity` and `-infinity` | `isfinite(now())` → true |
| `to_char(time, template)` | A text | `to_char(now(), 'YYYY-MM-DD')` |
| `to_date(text, template)` | A DATE | `to_date('25 Mar 2024', 'DD Mon YYYY')` |
| `to_timestamp(text, template)` | A TIMESTAMPTZ | `to_timestamp('2024-03-25', 'YYYY-MM-DD')` |
| `to_timestamp(seconds)` | Seconds since 1970 | `to_timestamp(1711377000)` |

Templates have the patterns of PostgreSQL. What a template of `to_date` or `to_timestamp` does not name is the first of
its kind, and the year is then 1 BC, as there. The most common ones:

| Pattern | Meaning |
|---------|---------|
| `YYYY`, `YY`, `MM`, `DD`, `DDD` | Year, month, day of the month and of the year |
| `HH24`, `HH12`, `MI`, `SS`, `MS`, `US` | Hour, minute, second, and its fraction |
| `AM` or `PM` | Morning or afternoon, with `HH12` |
| `Month`, `Mon`, `Day`, `Dy` | Names, also as `MONTH` or `month` |
| `IYYY`, `IW`, `ID` | Year, week and day of ISO 8601 |
| `TZ`, `OF`, `TZH`, `TZM` | The time zone, as `KST` and `+09`, and the hours and minutes of its offset |
| `BC` or `AD` | Whether the year is before the year 1 |
| `FM` before a pattern | Without zeros and blanks that fill up |
| `TM` before a name | In the language of the server, which is English |
| `"text"` | The text itself |

### Array Functions

A NULL array counts as an empty one in `array_append`, `array_prepend` and `array_cat`. `array_append`,
`array_prepend`, `array_position`, `array_positions` and `array_remove` take arrays of one dimension only.

| Function | Description | Example |
|----------|-------------|---------|
| `cardinality(array)` | Number of elements | `cardinality(ARRAY[1,2])` → 2 |
| `array_length(array, 1)` | The same, but NULL for an empty array | `array_length(ARRAY[1,2], 1)` → 2 |
| `array_length(array, n)`, `array_ndims(array)`, `array_dims(array)` | The length of the dimension n, their number, and all of them as a text | `array_dims(ARRAY[[1,2,3],[4,5,6]])` → [1:2][1:3] |
| `array_append(array, value)` | Add at the end | `array_append(ARRAY[1,2], 3)` → {1,2,3} |
| `array_prepend(value, array)` | Add at the beginning | `array_prepend(0, ARRAY[1,2])` → {0,1,2} |
| `array_cat(array, array)` | Join two arrays, or a list of arrays and one more | `array_cat(ARRAY[[1,2]], ARRAY[3,4])` → {{1,2},{3,4}} |
| `array_position(array, value, start)` | Index of the first, or NULL | `array_position(ARRAY[5,6], 6)` → 2 |
| `array_positions(array, value)` | All indexes | `array_positions(ARRAY[5,6,5], 5)` → {1,3} |
| `array_remove(array, value)` | Without a value | `array_remove(ARRAY[5,6,5], 5)` → {6} |
| `array_shuffle(array)`, `array_sample(array, n)` | All elements, or `n` of them, in a random order | `array_sample(ARRAY[5,6,7], 2)` → {7,5} |
| `array_replace(array, from, to)` | With another value | `array_replace(ARRAY[5,6], 5, 7)` → {7,6} |
| `enum_range(value)` | All values of the enum | `enum_range(NULL::status)` → {open,running,done} |
| `enum_range(from, to)` | Those between two, NULL for no limit | `enum_range(NULL, 'running'::status)` → {open,running} |
| `enum_first(value)`, `enum_last(value)` | The first and the last value | `enum_last(NULL::status)` → done |
| `trim_array(array, n)` | Without the last n elements | `trim_array(ARRAY[5,6,7], 1)` → {5,6} |
| `array_fill(value, ARRAY[n, ...])` | The value n times, with a length for each dimension | `array_fill(0, ARRAY[2,3])` → {{0,0,0},{0,0,0}} |
| `array_to_string(array, sep, null)` | As a text | `array_to_string(ARRAY[1,2], '-')` → '1-2' |
| `string_to_array(text, sep, null)` | From a text | `string_to_array('a,b', ',')` → {a,b} |

### JSON Functions

The functions whose name begins with `jsonb_` give a JSONB, those with `json_` a JSON.

| Function | Description | Example |
|----------|-------------|---------|
| `to_json(value)`, `to_jsonb(value)` | Any value as JSON | `to_jsonb(ARRAY[1,2])` → `[1, 2]` |
| `json_build_object(key, value, ...)` | An object | `jsonb_build_object('a', 1)` → `{"a": 1}` |
| `json_build_array(value, ...)` | An array | `json_build_array(1, 'x')` → `[1, "x"]` |
| `json_object(texts)`, `json_object(keys, values)` | An object of strings | `jsonb_object('{a,1}')` → `{"a": "1"}` |
| `JSON_OBJECT(key: value, ...)` | An object, see below | `JSON_OBJECT('id': 1)` → `{"id" : 1}` |
| `JSON_ARRAY(value, ...)`, `JSON_ARRAY(query)` | An array, see below | `JSON_ARRAY(1, 'x', NULL)` → `[1, "x"]` |
| `row_to_json(row)` | A row as an object, as `to_json(row)` | `SELECT row_to_json(t) FROM t` |
| `array_to_json(array)` | An array, as `to_json(array)` | `array_to_json(ARRAY[1,2])` → `[1,2]` |
| `json_typeof(json)` | `object`, `array`, `string`, `number`, `boolean` or `null` | `jsonb_typeof('[1]')` → `array` |
| `json_array_length(json)` | How many elements | `jsonb_array_length('[1,2]')` → `2` |
| `json_extract_path(json, key, ...)`, `json_extract_path_text` | As `#>` and `#>>` | `jsonb_extract_path('{"a":[5]}', 'a', '0')` → `5` |
| `jsonb_set(json, path, new, add)` | With another value at the path. `add` is true if left out: a key that is not there is added | `jsonb_set('{"a":1}', '{b}', '2')` → `{"a": 1, "b": 2}` |
| `jsonb_set_lax(json, path, new, add, if_null)` | As `jsonb_set`, but a NULL as the new value is `null`, or what `if_null` says: `use_json_null`, `delete_key`, `return_target` or `raise_exception` | `jsonb_set_lax('{"a":1}', '{a}', NULL)` → `{"a": null}` |
| `jsonb_insert(json, path, new, after)` | With a new element in an array, or a new key | `jsonb_insert('[1,3]', '{1}', '2')` → `[1, 2, 3]` |
| `json_strip_nulls(json)` | Without the fields that are null | `jsonb_strip_nulls('{"a":null}')` → `{}` |
| `jsonb_pretty(json)` | With one element in a line | |

`JSON_OBJECT`, `JSON_ARRAY` and the aggregates `JSON_OBJECTAGG` and `JSON_ARRAYAGG` are those of the SQL standard, and
take more than values:

```sql
CREATE TABLE members (id INTEGER PRIMARY KEY, name TEXT, email TEXT);
SELECT JSON_OBJECT('id': id, 'name' VALUE name, 'email': email ABSENT ON NULL RETURNING JSONB) FROM members;
SELECT JSON_ARRAYAGG(name ORDER BY id), JSON_OBJECTAGG(id: name WITH UNIQUE KEYS) FROM members;
SELECT JSON_ARRAY(SELECT name FROM members ORDER BY id);
```

- `ABSENT ON NULL` leaves values out that are NULL, as the arrays do without a word. `NULL ON NULL` keeps them, as the
  objects do.
- `WITH UNIQUE KEYS` makes it an error if an object has a key twice.
- `RETURNING` says the type: JSON, JSONB or a text. Without it, the result is a JSON, or a JSONB if one of the values
  is one.
- `value FORMAT JSON` takes a text for a document, and not for a string.
- `value IS JSON`, `IS JSON OBJECT`, `ARRAY` or `SCALAR` says whether a text is a document. `IS JSON WITH UNIQUE KEYS`
  looks at the keys too.

These functions give rows. They stand in `FROM`:

| Function | Columns |
|----------|---------|
| `json_each(object)`, `json_each_text(object)` | `key`, `value` |
| `json_array_elements(array)`, `json_array_elements_text(array)` | `value` |
| `json_to_record(object)`, `json_to_recordset(array of objects)` | Those in `AS t (id INTEGER, name TEXT)` |
| `json_populate_record(row, object)`, `json_populate_recordset(row, array of objects)` | Those of the row, which can be `NULL::users` |

```sql
SELECT id, value FROM users, LATERAL jsonb_array_elements_text(profile->'tags') AS tag;
```

### JSONPATH

A path into a JSONB, with conditions. It begins at the document, `$`, and each step leads on from there.

```sql
CREATE TABLE orders (id INTEGER PRIMARY KEY, data JSONB);
INSERT INTO orders VALUES
    (1, '{"by": "Kim", "items": [{"name": "pen", "price": 2, "tags": ["new"]}, {"name": "desk", "price": 80}]}');

SELECT jsonb_path_query(data, '$.items[*] ? (@.price < 10).name') FROM orders;  -- "pen"
SELECT id FROM orders WHERE data @? '$.items[*].tags[*] ? (@ == "new")';
SELECT id FROM orders WHERE data @@ '$.items[*].price > 50';
SELECT jsonb_path_query_array(data, '$.items[*] ? (@.price > $min).name', '{"min": 1}') FROM orders;
```

| Step | Leads to |
|------|----------|
| `$`, `@`, `$name` | The document, the item that the condition is about, a value of `vars` |
| `.name`, `."a name"`, `.*` | The value of a key, all values |
| `[0]`, `[1 to last]`, `[0, last - 1]`, `[*]` | Elements. The first one is 0 |
| `.**`, `.**{2}`, `.**{1 to last}` | Everything below, or what is so many levels below |
| `? (condition)` | The same item if the condition is true |
| `.size()`, `.type()`, `.keyvalue()` | How many elements, the name of the type, an object for each key |
| `.abs()`, `.floor()`, `.ceiling()`, `.double()` | A number |
| `.datetime()`, `.datetime("DD/MM/YYYY")` | A date, a time or both, which can be compared |

A condition has `==`, `!=`, `<`, `<=`, `>`, `>=`, `&&`, `||`, `!`, `exists (path)`, `starts with "text"`,
`like_regex "pattern" flag "i"` and `(condition) is unknown`. Numbers have `+`, `-`, `*`, `/` and `%`.

A path is `lax` if it does not say `strict` in front. Then a step for keys takes the elements of an array one by
one, and what is not there is no error. In a `strict` path it is one.

| Function | Gives |
|----------|-------|
| `jsonb_path_query(json, path [, vars [, silent]])` | A row for each item |
| `jsonb_path_query_array(...)`, `jsonb_path_query_first(...)` | All of them as an array, the first one |
| `jsonb_path_exists(...)` | Whether there is one, as `@?` |
| `jsonb_path_match(...)` | The boolean that the path leads to, as `@@` |

`silent => true` makes NULL or no row of an error, as the operators do. The functions whose names end in `_tz` can
compare a time that has a zone with one that has none, which counts as one in the zone of the session.

`JSON_VALUE(json, path)`, `JSON_QUERY(json, path)` and `JSON_EXISTS(json, path)` take such a path too. They give a
value as a text, an object or array as JSONB, and whether there is something.

A GIN index on the column finds the rows for `@?` and `@@` if the path has keys, or values behind `==`.

### Full-Text Search

A `TSVECTOR` is a document as search sees it: its words in one form each, such as `run` for "running", with their
places. A `TSQUERY` is what somebody looks for. `document @@ query` says whether they fit.

```sql
CREATE TABLE articles (
    id INTEGER PRIMARY KEY,
    title TEXT,
    body TEXT,
    document TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(body, '')), 'B')
    ) STORED
);
CREATE INDEX articles_document ON articles USING GIN (document);
INSERT INTO articles (id, title, body) VALUES (1, 'Running a database', 'It runs on one machine.');

SELECT title, ts_headline('english', body, query), ts_rank(document, query)
FROM articles, websearch_to_tsquery('english', 'run -cloud') AS query
WHERE document @@ query
ORDER BY ts_rank(document, query) DESC;
```

| Query | Finds documents with |
|-------|----------------------|
| `'cat & dog'` | both words |
| `'cat \| dog'` | one of them |
| `'!cat'` | no `cat` |
| `'big <-> dog'`, `'big <2> dog'` | `dog` right behind `big`, or two words behind it |
| `'data:*'` | a word that begins with `data` |
| `'cat:AB'` | `cat` at a place with the weight A or B |

| Function | Description | Example |
|----------|-------------|---------|
| `to_tsvector(text)` | A document. JSON and JSONB have the words of their strings | `to_tsvector('The fat cats')` → `'cat':3 'fat':2` |
| `jsonb_to_tsvector(json, parts)` | The words of some parts of a JSONB: `'"all"'` or a list of `"string"`, `"numeric"`, `"boolean"` and `"key"`. `json_to_tsvector` takes a JSON | `jsonb_to_tsvector('{"pet": "cat"}', '["key"]')` → `'pet':1` |
| `to_tsquery(text)` | A query with the operators above | `to_tsquery('cats & !dogs')` → `'cat' & !'dog'` |
| `plainto_tsquery(text)` | One that asks for all words | `plainto_tsquery('fat cats')` → `'fat' & 'cat'` |
| `phraseto_tsquery(text)` | One that asks for the words in this order | `phraseto_tsquery('fat cats')` → `'fat' <-> 'cat'` |
| `websearch_to_tsquery(text)` | What people type into a search field: `"fat cats" or -dogs`. No text is an error | |
| `ts_headline(text, query [, options])` | The part of a text that fits best, with marks around the words. In JSON, that of each text | `ts_headline('Fat cats', to_tsquery('cat'))` → `Fat <b>cats</b>` |
| `ts_rank(document, query [, norm])` | How often the words are there. `ts_rank_cd` looks at how close they are. Both take four numbers for the weights D, C, B and A in front | |
| `setweight(document, weight [, words])` | With a weight at the places, A to D | `setweight('cat:1', 'A')` → `'cat':1A` |
| `strip(document)`, `length(document)` | Without places, and the number of words | `length('a b'::TSVECTOR)` → 2 |
| `ts_delete(document, word)`, `ts_filter(document, weights)` | Without a word or a list of them, and only places with these weights | `ts_filter('a:1A b:2', '{a}')` → `'a':1A` |
| `tsvector_to_array(document)`, `array_to_tsvector(words)` | The words as an array, and back | `tsvector_to_array('b a')` → {a,b} |
| `numnode(query)`, `querytree(query)` | How many words and operators it has, and the part that an index can answer | `numnode('a & b')` → 3 |
| `tsquery_phrase(query, query [, distance])` | As `<->`, or so many words behind it | `tsquery_phrase('a', 'b', 3)` → `'a' <3> 'b'` |

The functions that read a text can have the name of a **configuration** as their first argument. There are two:
`english`, which knows stems and leaves out words such as "the", and `simple`, which only makes small letters.
Without a name it is `english`. Words in other languages than English stay as they are, so `검색` does not find
`검색을`, and `검색:*` does.

An index on an expression needs the same configuration in the query: `WHERE to_tsvector('english', body) @@ ...`.
It has the words and not their places, so a query with `<->` also looks at the rows. One such as `!cat`, which most
rows fit, reads the whole table.

Texts, places, ranks and headlines are those of PostgreSQL. Dictionaries, `ts_rewrite`, `ts_stat`, `ts_debug` and
`tsvector_update_trigger` are not there.

### Number Templates

| Function | Description | Example |
|----------|-------------|---------|
| `to_char(number, template)` | A text | `to_char(1234.5, 'FM9,999.00')` → '1,234.50' |
| `to_number(text, template)` | A NUMERIC | `to_number('1,234.5-', '9,999.9MI')` → -1234.5 |

`9` is a digit, and `0` one that is also shown if it is a leading or trailing zero. Others are `.`,
`,`, `S`, `MI`, `PL`, `SG` and `PR` for the sign, `FM`, `V`, `EEEE`, `RN` and `TH`. A number that has
too many digits for the template is shown as `#`.

### Aggregate Functions

| Function | Description | Example |
|----------|-------------|---------|
| `count(*)` | Row count | `SELECT count(*) FROM users` |
| `count(expr)` | Non-null count | `SELECT count(email) FROM users` |
| `count(DISTINCT expr)` | Distinct count | `SELECT count(DISTINCT city) FROM users` |
| `sum(expr)` | Sum. BIGINT for INTEGER, NUMERIC for BIGINT | `SELECT sum(amount) FROM orders` |
| `avg(expr)` | Average. NUMERIC for whole numbers and NUMERIC | `SELECT avg(price) FROM products` |
| `min(expr)` | Minimum | `SELECT min(created_at) FROM posts` |
| `max(expr)` | Maximum | `SELECT max(score) FROM games` |
| `string_agg(expr, delim)` | Concat strings | `SELECT string_agg(name, ', ') FROM users` |
| `array_agg(expr)` | Collect array | `SELECT array_agg(tag) FROM tags` |
| `json_agg(expr)`, `jsonb_agg(expr)` | JSON array. `json_agg_strict` leaves NULL out | `SELECT json_agg(tag) FROM tags` |
| `json_object_agg(key, value)`, `jsonb_object_agg(key, value)` | JSON object. With `_strict` behind the name, it leaves values out that are NULL, with `_unique` a key cannot be there twice, and `_unique_strict` does both | `SELECT json_object_agg(name, age) FROM users` |
| `JSON_ARRAYAGG(expr)`, `JSON_OBJECTAGG(key: value)` | The same in the words of the standard, see [JSON Functions](#json-functions) | `SELECT JSON_ARRAYAGG(tag) FROM tags` |
| `bool_and(expr)` | Logical AND | `SELECT bool_and(active) FROM users` |
| `bool_or(expr)` | Logical OR | `SELECT bool_or(premium) FROM users` |
| `bit_and(expr)`, `bit_or(expr)`, `bit_xor(expr)` | Of the bits of whole numbers | `SELECT bit_or(flags) FROM users` |
| `variance(expr)`, `stddev(expr)` | How far the values are from their average, as if they were a sample. `var_pop` and `stddev_pop` take them for all that there are. NUMERIC for whole numbers and NUMERIC | `SELECT stddev(age) FROM users` |
| `corr(y, x)`, `covar_pop`, `covar_samp`, `regr_slope`, `regr_intercept`, `regr_r2` ... | What two columns have to do with each other, a REAL | `SELECT corr(price, sales) FROM products` |
| `any_value(expr)` | One of the values that are not NULL | `SELECT any_value(name) FROM users` |
| `range_agg(expr)`, `range_intersect_agg(expr)` | All [ranges](#range-types), or what they have in common | `SELECT range_agg(during) FROM bookings` |

These need the values in an order, which stands behind the call: `percentile_cont(0.5) WITHIN GROUP (ORDER BY price)`.

| Function | Description | Example |
|----------|-------------|---------|
| `percentile_cont(part)` | The value that this part of them is below, between two of them if it has to be: 0.5 is the median. Of numbers, or of INTERVAL. A list of parts gives a list | `percentile_cont(0.5) WITHIN GROUP (ORDER BY price)` |
| `percentile_disc(part)` | The same, always one of the values, of any type | `percentile_disc(ARRAY[0.5, 0.95]) WITHIN GROUP (ORDER BY took)` |
| `mode()` | The value that comes most often | `mode() WITHIN GROUP (ORDER BY city)` |
| `rank(value, ...)`, `dense_rank` | The place that a row with these values would have among the others | `rank(1200) WITHIN GROUP (ORDER BY score DESC)` |
| `percent_rank(value, ...)`, `cume_dist` | The same as a part of all rows, from 0 to 1 | `cume_dist(1200) WITHIN GROUP (ORDER BY score)` |

```sql
SELECT city, percentile_cont(0.5) WITHIN GROUP (ORDER BY age) AS median, rank(30) WITHIN GROUP (ORDER BY age)
FROM users GROUP BY city;
```

### Sequence Functions

| Function | Description | Example |
|----------|-------------|---------|
| `nextval(sequence)` | Takes the next number | `nextval('users_id_seq')` → 7 |
| `currval(sequence)` | The last one that this session has taken | `currval('users_id_seq')` → 7 |
| `lastval()` | The last one that this session has taken from any sequence | `lastval()` → 7 |
| `setval(sequence, number [, is_taken])` | The numbers go on behind this one, or with it if `is_taken` is FALSE | `setval('users_id_seq', 20)` → 20 |
| `pg_get_serial_sequence(table, column)` | The sequence of a column | `pg_get_serial_sequence('users', 'id')` → 'public.users_id_seq' |

The name is a text with the name as in a statement: `nextval('"Orders_id_seq"')` with capital letters.
`nextval('users_id_seq'::regclass)` is the same. A query that calls `nextval` or `setval` is a change, so it waits for
the session that is changing something, and fails in a transaction that is READ ONLY.

### System Functions

| Function | Description | Example |
|----------|-------------|---------|
| `version()` | Database version | `version()` → 'Silica 0.3.0' |
| `current_user` | Current username | `current_user` → 'postgres' |
| `current_database()` | Current database | `current_database()` → 'mydb' |
| `gen_random_uuid()`, `uuidv4()` | A random UUID | `gen_random_uuid()` → 'a0eebc99-...' |
| `uuidv7([shift])` | A UUID that begins with the time, so that new keys go to the end of an index | `uuidv7()` → '019b6f1c-...' |
| `uuid_extract_timestamp(uuid)` | The time in a UUID of the version 1 or 7 | `uuid_extract_timestamp(uuidv7())` → 2026-12-30 ... |
| `uuid_extract_version(uuid)` | The version of a UUID | `uuid_extract_version(uuidv7())` → 7 |
| `pg_is_in_recovery()` | Whether another one of [three servers](THREE_SERVERS.md) takes the changes | `pg_is_in_recovery()` → FALSE |
| `pg_postmaster_start_time()` | When the database was opened | `pg_postmaster_start_time()` → 2027-01-31 09:00:00+00 |
| `pg_stat_reset()` | Begins the numbers of [the statistics](OPERATIONS_GUIDE.md#4-what-is-used) again, only for a superuser | `pg_stat_reset()` |
| `pg_stat_reset_shared(what)` | The same for `'archiver'` or `'bgwriter'` | `pg_stat_reset_shared('archiver')` |
| `pg_backend_pid()` | The number of the session, as in `pg_locks`, for [stopping its statement](#stopping-a-statement) | `pg_backend_pid()` → 3 |
| `txid_current()` | Current transaction ID | `txid_current()` → 42 |
| `pg_table_size(table)` | The bytes of a table, without its indexes | `pg_table_size('users')` → 4096 |

---

## Indexes

### CREATE INDEX

```text
CREATE [UNIQUE] INDEX [CONCURRENTLY] [[IF NOT EXISTS] index_name]
ON table_name [USING method] (
    {column | function(...) | (expression)} [ASC | DESC] [NULLS {FIRST | LAST}], ...
) [INCLUDE (column, ...)] [NULLS [NOT] DISTINCT] [WHERE condition];
```

An index finds the rows for these conditions, in WHERE of a SELECT, an UPDATE and a DELETE:

- `column = value`, `column IN (...)`, `column = ANY (array)`, `column IS NULL`, and OR between them
- `<`, `<=`, `>`, `>=` and `BETWEEN`, also of rows: `(created_at, id) < ('2024-05-01', 17)`
- `column LIKE 'abc%'`, with a text at the beginning of the pattern

A value is a constant, a parameter, or a column of the query around a subquery: `WHERE p.user_id = u.id`. It can be
a subquery too, and so can the list of IN, if it does not read the table: `user_id IN (SELECT id FROM banned)`. EXISTS
gives values too: `EXISTS (SELECT 1 FROM users u WHERE u.id = p.user_id AND u.email = 'a@b.c')` finds the posts in an
index on `user_id`. An index of several columns finds the rows for its first column, or for its first columns with
`AND` between them. All but the last of these need values, and the last one can have a range:
`user_id = 5 AND created_at > '2024-05-01'` for an index on `(user_id, created_at)`.

If the condition fits more than a quarter of the rows, the query reads the whole table, which is faster then. Of
several indexes, it takes the one with the fewest rows. It looks into the indexes to guess how many these are, so
ANALYZE is not needed for this.

`ORDER BY created_at DESC LIMIT 20` reads the last entries of an index on `created_at`, and `min(created_at)` and
`max(created_at)` read one. An index on `(user_id, created_at)` does so for `WHERE user_id = 5 ORDER BY created_at
DESC LIMIT 20`, and one that begins with `user_id` for `SELECT DISTINCT ON (user_id) ... LIMIT 20`. ORDER BY can have
more columns behind those of the index. It has to ask for NULLs where they are without NULLS FIRST or LAST, unless the
column has none.

A join looks for the rows of one table in an index on the column that the ON condition compares, if the other
table has few rows that fit: `users u JOIN posts p ON p.user_id = u.id WHERE u.id = 5` reads the posts of one user
through an index on `user_id`. Each table of a LEFT JOIN can be that one, but the first. ORDER BY with a LIMIT
reads the first table of a join in the order of its index.

All of this also finds rows inside a view, a subquery in FROM and a [WITH query](#common-table-expressions-ctes) that is
read once, for a condition, a join or an ORDER BY outside of it:

- What the column stands for is what the index has: a column of the table, or `upper(name)` for an index of this
  expression.
- A condition goes into both sides of a UNION, and only into the first one of an EXCEPT.
- If the query has GROUP BY, DISTINCT ON or a window function, the column is one of GROUP BY, of DISTINCT ON or of every
  PARTITION BY: `WHERE user_id = 5` for a view with the number of posts of each user.
- The query has no LIMIT, OFFSET or FOR UPDATE.

The condition of a [policy](#row-level-security) finds rows too, together with that of the query. For `tenant_id =
current_setting('app.tenant_id')::int`, make an index with `tenant_id` first.

A query that needs only the indexed columns and the included ones reads the index and not the table: `SELECT count(*)
FROM posts WHERE status = 'draft'` with an index on `status`. Without a condition, it reads the smallest index that has
what it needs, if that is much smaller than the table. EXPLAIN calls this an `Index Only Scan`, and EXPLAIN ANALYZE
counts the rows that it needed from the table all the same as `Heap Fetches`. The key of an index does not have every
value as it was written: not one of REAL, INTERVAL, INET, CITEXT or NUMERIC without a precision, and of a long text only
the first part. What stands in INCLUDE is there whole.

The name of an index belongs to the whole database. Without one, the index gets the name that PostgreSQL would give it,
such as `users_email_idx`.

**An index of an expression** finds the rows for `lower(email) = 'a@b.c'` and the other conditions above if it has
`lower(email)`, written in the same way. The expression reads one row and gives the same value each time: a subquery,
an aggregate function, `now()`, `random()` and a function of your own that is not IMMUTABLE are errors.

**An index with a WHERE** has the rows for which the condition is true, and a UNIQUE one keeps only those apart.
A query uses it if its own condition says that no other row fits: `WHERE email = 'a@b.c' AND deleted_at IS NULL`
for an index with `WHERE deleted_at IS NULL`. The condition can be there in the same words, or follow from what
the query says about the column: `n = 5`, `n > 5` and `n IN (4, 5)` are enough for an index with `WHERE n > 3`, and
`n > 2` is not. Any comparison of `n` is enough for `WHERE n IS NOT NULL`.

A UNIQUE index lets any number of rows with NULL in, because a NULL is not equal to another one. With `NULLS NOT
DISTINCT` it is.

ASC, DESC, NULLS FIRST and LAST, a COLLATE and an operator class are kept, and change nothing. `WITH (...)` is read and
forgotten.

**Index methods:**
- `BTREE` (default) — B+Tree index
- `HASH` — The same as `BTREE`
- `GIST` — For [ranges](#range-types): finds those that overlap another one, have a value in them and so on. Each
  row has two entries. The other columns of such an index find rows only together with the range, by one value or a
  list: `USING gist (room, during)` for `room = 3 AND during && $1`. For all other types it is the same as `BTREE`,
  and `CREATE EXTENSION btree_gist`, which PostgreSQL needs for them, brings the names of the operator classes
- `GIN` — Generalized Inverted Index for `@>` of arrays and JSONB, for `@@` of full-text search, and for LIKE with the
  operator class [`gin_trgm_ops`](#pg_trgm). It has an entry for each element of each row, so it can be larger than
  the table. An index of several columns finds rows by any of them, and by several at once: `USING gin (first
  gin_trgm_ops, last gin_trgm_ops)`. It can have columns such as an INTEGER beside those, which it finds by one value or
  a list: `USING gin (tenant_id, tags)` for `tenant_id = 5 AND tags @> '{new}'`. PostgreSQL needs `CREATE EXTENSION
  btree_gin` for that
- `BRIN` — Only a name. PostgreSQL has it for tables that are larger than the memory and come in the order of a column,
  such as logs. Silica takes the statement, so that the schemas that have one load, and says in a notice that the index
  has no entries. A `BTREE` index of the same column finds the rows

**Examples:**
```sql
-- B+Tree index (default)
CREATE INDEX idx_users_email ON users(email);

-- Unique index
CREATE UNIQUE INDEX idx_users_username ON users(username);

-- Multi-column index
CREATE INDEX idx_posts_user_status ON posts(user_id, status);

-- With the values of another column
CREATE INDEX idx_posts_slug ON posts(slug) INCLUDE (title);

-- One account for each address, in whatever letters
CREATE UNIQUE INDEX idx_users_address ON users (lower(email));

-- One open order for each user
CREATE UNIQUE INDEX idx_orders_open ON orders (user_id) WHERE status = 'open';

-- GIN index (JSONB)
CREATE INDEX idx_users_profile ON users USING GIN (profile);

-- GiST index (ranges)
CREATE INDEX idx_bookings_during ON bookings USING gist (room, during);

-- CONCURRENTLY is allowed and changes nothing: other statements wait
CREATE INDEX CONCURRENTLY idx_large_table ON large_table(name);
```

### DROP INDEX

```text
DROP INDEX [CONCURRENTLY] [IF EXISTS] index_name [, ...] [CASCADE | RESTRICT];
ALTER INDEX [IF EXISTS] index_name RENAME TO new_name;
```

The index of a PRIMARY KEY or UNIQUE goes only with `ALTER TABLE ... DROP CONSTRAINT`, and gets another name
together with the constraint. A unique index that a foreign key needs goes with `CASCADE`, and the foreign
key with it.

### REINDEX

```sql
REINDEX INDEX index_name;
REINDEX TABLE table_name;
REINDEX SCHEMA schema_name;
REINDEX DATABASE;
```

### VACUUM, ANALYZE, CLUSTER and CHECKPOINT

```text
VACUUM [(option, ...)] [table_name [(column_name, ...)], ...];
ANALYZE [(option, ...)] [table_name [(column_name, ...)], ...];
CLUSTER [table_name [USING index_name]];
CHECKPOINT;
```

`ANALYZE`, and `VACUUM ANALYZE`, look at 30,000 rows of each table, and say in `pg_stats` what is in its columns: the
share of NULL, how many different values there are, the common ones, and how the others are spread. See the
[Operations Guide](OPERATIONS_GUIDE.md#analyze). Otherwise VACUUM and CLUSTER only check the names: the space of
deleted rows is used again without them, and an index does not order the rows of its table. VACUUM cannot run in a
transaction, as in PostgreSQL. `CHECKPOINT` moves a log that has become long into the file of the database, which
Silica also does by itself. It needs the role `pg_checkpoint`.

---

## Views

### CREATE VIEW

```text
CREATE [OR REPLACE] VIEW view_name [(column_name, ...)] [WITH (option [= value] [, ...])]
    AS query [WITH [LOCAL | CASCADED] CHECK OPTION];
ALTER VIEW [IF EXISTS] view_name { SET (option [= value] [, ...]) | RESET (option [, ...]) };
ALTER VIEW [IF EXISTS] view_name RENAME TO new_name;
ALTER VIEW [IF EXISTS] view_name RENAME [COLUMN] old_name TO new_name;
ALTER VIEW [IF EXISTS] view_name ALTER [COLUMN] column_name { SET DEFAULT expression | DROP DEFAULT };
ALTER VIEW [IF EXISTS] view_name SET SCHEMA schema_name;
```

**Example:**
```sql
CREATE VIEW active_users AS
SELECT id, username, email
FROM users
WHERE last_login > current_timestamp - INTERVAL '1 day';
ALTER VIEW active_users RENAME COLUMN username TO login;
```

- As in PostgreSQL, a view keeps what its query has found when it was made. `SELECT *` stands for the columns that the
  tables had then, and `pg_views` has their names. A column that comes later is not in the view.
- If a table, a column or another view in the query gets another name, the view follows, and its own columns keep
  their names.
- A column that a view reads cannot get another type, and `DROP COLUMN` needs `CASCADE`, which drops the view too.
- The options are `security_invoker`, `security_barrier` and `check_option`, which is `local` or `cascaded`. With
  `security_invoker = true` the view reads and changes its tables with the privileges and the
  [policies](#row-level-security) of the user of the statement, and not with those of its owner. Each view is a
  `security_barrier`: what a query adds sees no rows that the view leaves out. The option is only kept.
- `CREATE OR REPLACE VIEW` can add columns behind the others. It cannot take one away or change its name or type.
- The body of a function does not follow.
- A view keeps no rows. Reading it costs what its query costs with the conditions of both, see
  [Indexes](#create-index-1).

#### Changing rows through a view

`INSERT`, `UPDATE`, `DELETE` and `COPY FROM` take a view that reads one table, without `WITH`, `DISTINCT`, `GROUP BY`,
`HAVING`, `LIMIT`, `OFFSET`, `UNION` and the like, and without aggregates, window functions and functions that give
several rows in its columns. They change the table. The view can also read another view of this kind. `MERGE` does not
take a view, as in PostgreSQL 16.

- A column of the view that is computed can only be read.
- `UPDATE` and `DELETE` find only the rows that the view shows. An `INSERT` can write a row that the view does not show,
  unless it has `WITH CHECK OPTION`. `LOCAL` asks for the condition of the view itself, and `CASCADED`, which is the
  usual one, also for those of the views that it reads.
- `INSERT ... ON CONFLICT DO UPDATE` is an error if the row that is there is none that the view shows.
- A column that an `INSERT` does not name gets the default that `ALTER VIEW` has given the column of the view, and
  otherwise that of the column behind it.
- Whoever owns a view needs the privileges for what it reads, and the user of the statement only those for the view.

```sql
CREATE VIEW published AS
SELECT id, user_id, title, status FROM posts WHERE status = 'published' WITH CHECK OPTION;
ALTER VIEW published ALTER COLUMN status SET DEFAULT 'published';
INSERT INTO published (id, user_id, title) VALUES (100, 1, 'Right away');
```

For any other view, and for what should happen instead, there are
[INSTEAD OF triggers](#triggers-that-do-the-work-of-a-statement).

### DROP VIEW

```text
DROP VIEW [IF EXISTS] view_name [, ...] [CASCADE | RESTRICT];
```

It is an error if another view reads this one, unless the statement names that too. `CASCADE` drops both.

### Materialized Views

```text
CREATE MATERIALIZED VIEW [IF NOT EXISTS] view_name [(column_name, ...)] AS query [WITH [NO] DATA];
REFRESH MATERIALIZED VIEW [CONCURRENTLY] view_name [WITH [NO] DATA];
ALTER MATERIALIZED VIEW [IF EXISTS] view_name RENAME TO new_name;
ALTER MATERIALIZED VIEW [IF EXISTS] view_name RENAME [COLUMN] old_name TO new_name;
ALTER MATERIALIZED VIEW [IF EXISTS] view_name SET SCHEMA schema_name;
DROP MATERIALIZED VIEW [IF EXISTS] view_name [, ...] [CASCADE | RESTRICT];
```

A materialized view keeps the rows of its query, so reading it costs no more than reading a table, and it can have
indexes. The rows stay as they are until REFRESH runs the query again.

```sql
CREATE MATERIALIZED VIEW posts_per_user AS
SELECT user_id, count(*) AS post_count FROM posts GROUP BY user_id;
CREATE UNIQUE INDEX ON posts_per_user (user_id);
SELECT post_count FROM posts_per_user WHERE user_id = 1;
REFRESH MATERIALIZED VIEW posts_per_user;
```

- With `WITH NO DATA`, the view has no rows, and it is an error to read it before the first REFRESH.
- Nobody waits for a REFRESH to read the view: until it is committed, the others see the rows before it.
  `CONCURRENTLY` changes nothing. As in PostgreSQL, it is only for a view that has rows and a unique index over plain
  columns.
- No other statement changes the rows. A trigger can call REFRESH to keep the view up to date:

```sql
CREATE FUNCTION refresh_posts_per_user() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  REFRESH MATERIALIZED VIEW posts_per_user;
  RETURN NULL;
END $$;
CREATE TRIGGER refresh_posts_per_user AFTER INSERT OR UPDATE OR DELETE ON posts
FOR EACH STATEMENT EXECUTE FUNCTION refresh_posts_per_user();
```

- Its query keeps what it has found, like that of a [view](#create-view).
- `.dump` and `pg_dump` write the query and not the rows. REFRESH fills the view when the dump is loaded.

---

## Triggers

### CREATE TRIGGER

```text
CREATE [OR REPLACE] [CONSTRAINT] TRIGGER trigger_name
{BEFORE | AFTER | INSTEAD OF} {INSERT | UPDATE [OF column, ...] | DELETE | TRUNCATE} [OR ...]
ON table_name
[FROM other_table]
[[NOT] DEFERRABLE] [INITIALLY {IMMEDIATE | DEFERRED}]
[REFERENCING {OLD | NEW} TABLE [AS] name [...]]
[FOR EACH {ROW | STATEMENT}]
[WHEN (condition)]
{EXECUTE FUNCTION function_name('argument', ...) | AS 'statement; ...'};
```

The function is one in [PL/pgSQL](#plpgsql) that `RETURNS trigger`. `NEW` is the row after the change and
`OLD` the one before, in the function and in WHEN. INSERT has no `OLD` and DELETE has no `NEW`: their columns
are NULL.

```sql
CREATE FUNCTION set_updated_at() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  NEW.updated_at := now();
  RETURN NEW;
END;
$$;

CREATE TRIGGER orders_updated_at
BEFORE UPDATE ON orders
FOR EACH ROW
WHEN (OLD.* IS DISTINCT FROM NEW.*)
EXECUTE FUNCTION set_updated_at();
```

- What a BEFORE trigger for each row returns is the row that is written. With NULL, nothing happens to this
  row. What other triggers return does not matter.
- The function also has `TG_OP` (`'INSERT'` and so on), `TG_TABLE_NAME`, `TG_NAME`, `TG_WHEN`, `TG_LEVEL` and the
  arguments in `TG_ARGV[0]` to `TG_ARGV[TG_NARGS - 1]`. `TG_RELID::regclass` is the table with its schema.
- `to_jsonb(NEW)` and `ROW(NEW.*)` take the whole row, for a table that keeps what has changed.

With AS, the body stands in the trigger itself. It has one or more `INSERT`, `UPDATE`, `DELETE`, `MERGE` or
`SELECT` statements, and cannot give the row other values:

```sql
CREATE TRIGGER note_price
AFTER UPDATE OF price ON products
FOR EACH ROW
WHEN (NEW.price <> OLD.price)
AS 'INSERT INTO price_log (product_id, old_price, new_price) VALUES (NEW.id, OLD.price, NEW.price)';
```

- A trigger is a part of the statement that fired it. An error in it is an error of that statement, and
  nothing of it stays.
- Triggers for each statement run once, also if no row changes: BEFORE ones first and AFTER ones last.
  BEFORE triggers for each row run before their row is written, and AFTER triggers when all rows are. For the
  same row, they go by name.
- A BEFORE trigger that changes the row in the table by a statement is an error (SQLSTATE 27000).
- A trigger can fire others and itself. `pg_trigger_depth()` says how deep they are, and is 0 in the `WHEN` of a
  trigger that a statement of yours fires. Without an end, it is the error `stack depth limit exceeded` (54001).
- Without FOR EACH, a trigger is for each statement.
- A trigger goes with its table to another name or schema, and its `UPDATE OF` and `WHEN` follow a column. A column that
  they name, and the function of a trigger, can be dropped only with `CASCADE`, which drops the trigger too. The names
  in a function do not follow, nor those in the statements behind `AS`, whose columns cannot get another name.

#### Triggers without a function of your own

Some functions for triggers are there already:

| Function | The row gets |
|---|---|
| `tsvector_update_trigger(words, config, text, ...)` | The words of the text columns in the column `words` |
| `tsvector_update_trigger_column(words, column, text, ...)` | The same, with the configuration that a column names |
| `moddatetime(column)` | The time of the change in a TIMESTAMP or TIMESTAMPTZ, with `CREATE EXTENSION moddatetime` |
| `suppress_redundant_updates_trigger()` | Nothing: an UPDATE leaves a row out if it would not change it |

```sql
CREATE TABLE articles (id SERIAL PRIMARY KEY, title TEXT, body TEXT, words TSVECTOR);

CREATE TRIGGER article_words
BEFORE INSERT OR UPDATE ON articles
FOR EACH ROW
EXECUTE FUNCTION tsvector_update_trigger(words, 'pg_catalog.english', title, body);

INSERT INTO articles (title, body) VALUES ('Quick foxes', 'They jumped over lazy dogs');
SELECT title FROM articles WHERE words @@ to_tsquery('fox & jump');
```

The configuration needs its schema. An UPDATE makes the words again if it sets one of the texts, also to the value that
it has: `UPDATE articles SET title = title` fills the column of rows from before the trigger.

#### All rows of a statement at once

An `AFTER` trigger can have the rows that the statement has changed as tables. `OLD TABLE` has them as they were, for
`UPDATE` and `DELETE`, and `NEW TABLE` as they are now, for `INSERT` and `UPDATE`:

```sql
CREATE FUNCTION count_orders() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  UPDATE customers c SET order_count = order_count + n
  FROM (SELECT customer_id, count(*) AS n FROM added GROUP BY customer_id) a
  WHERE c.id = a.customer_id;
  RETURN NULL;
END;
$$;

CREATE TRIGGER orders_counted
AFTER INSERT ON orders
REFERENCING NEW TABLE AS added
FOR EACH STATEMENT
EXECUTE FUNCTION count_orders();
```

For many rows, that is faster than a trigger for each of them. Such a trigger has one event and no `UPDATE OF`. A
trigger of a partitioned table sees the rows of all partitions, one of a partition only those of a statement that
names it. With `FOR EACH ROW` it cannot be on a partitioned table or a partition.

#### Triggers that wait

A `CONSTRAINT` trigger is an `AFTER` trigger for each row that can wait for the end of the transaction, as a foreign key
can. It checks what is only true when all statements are done:

```sql
CREATE FUNCTION check_balance() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF (SELECT sum(amount) FROM entries WHERE booking_id = NEW.booking_id) <> 0 THEN
    RAISE EXCEPTION 'booking % does not add up', NEW.booking_id USING ERRCODE = 'check_violation';
  END IF;
  RETURN NULL;
END;
$$;

CREATE CONSTRAINT TRIGGER balanced
AFTER INSERT OR UPDATE ON entries
DEFERRABLE INITIALLY DEFERRED
FOR EACH ROW
EXECUTE FUNCTION check_balance();
```

- It runs once for each row that has changed, with the rows of that time in `OLD` and `NEW`. `WHEN` is looked at when
  the row changes. An error of the function is one of `COMMIT`, which takes the transaction back.
- `SET CONSTRAINTS balanced IMMEDIATE` runs at once what waits, and `DEFERRED` puts it off.
- While something waits, the table cannot be changed by `ALTER TABLE`, `TRUNCATE` or `DROP TABLE` (55006).
- The table behind `FROM` is only for the eye. `CREATE OR REPLACE` does not take such a trigger.

#### Triggers that do the work of a statement

An `INSTEAD OF` trigger belongs to a view, and does what `INSERT`, `UPDATE` or `DELETE` of the view should do. It runs
for each row, and the view can be any query:

```sql
CREATE VIEW members AS
SELECT u.id, u.name, t.name AS team FROM users u JOIN teams t ON t.id = u.team_id;

CREATE FUNCTION change_member() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  UPDATE users SET name = NEW.name, team_id = (SELECT id FROM teams WHERE name = NEW.team)
  WHERE id = OLD.id;
  RETURN NEW;
END;
$$;

CREATE TRIGGER members_changed
INSTEAD OF UPDATE ON members
FOR EACH ROW
EXECUTE FUNCTION change_member();

UPDATE members SET team = 'red' WHERE name = 'Ann' RETURNING *;
```

- What the function returns is the row that `RETURNING` shows. With NULL, the row does not count as changed.
- `UPDATE ... FROM`, `DELETE ... USING` and `COPY FROM` take the view too. `MERGE` does not, and `ON CONFLICT` can only
  be `DO NOTHING` without columns.
- Such a trigger has no `WHEN` and no `UPDATE OF`. Who changes the view needs only the privilege for the view.
- A view that reads one with such a trigger cannot be changed itself, unless it has a trigger of its own.

#### Changing a trigger

`ALTER TABLE table_name {ENABLE | DISABLE} TRIGGER {trigger_name | ALL}` turns triggers on and off, and so does
`ALTER TRIGGER trigger_name {ENABLE | DISABLE}`. `ALTER TRIGGER trigger_name ON table_name RENAME TO new_name` gives one
another name.

### DROP TRIGGER

```text
DROP TRIGGER [IF EXISTS] trigger_name ON table_name;
```

---

## Functions

### CREATE FUNCTION

```text
CREATE [OR REPLACE] FUNCTION function_name(
    [IN | OUT | INOUT | VARIADIC] [parameter] type [DEFAULT expression], ...
)
[RETURNS {[SETOF] type | TABLE (column type, ...) | void | trigger}]
[LANGUAGE {sql | plpgsql}]
[IMMUTABLE | STABLE | VOLATILE]
[STRICT]
[SECURITY {INVOKER | DEFINER}]
[SET setting {= | TO} value | SET setting FROM CURRENT] ...
AS 'body';
```

The parts behind RETURNS can have any order. A body with quotes in it reads best between dollars, as in
`AS $$ ... $$`. Several functions can have one name, see [below](#several-functions-with-one-name).

- A call gives the arguments by their place or by name, as in `add(1, b => 2)`. Those with a DEFAULT can be
  left out.
- A STRICT function gives NULL without running if an argument is NULL.
- A VOLATILE function, which it is without a word, can change tables, and sees what the statement that calls
  it has changed so far. The others can only read.
- CREATE FUNCTION does not look for the tables and columns that the body names. A name that is not there is
  an error of the call.
- A function can call others and itself. Without an end, it is the error `stack depth limit exceeded` (54001).
- A type can be `table.column%TYPE`, and behind RETURNS the name of a table, for a row of it. `record` is a row
  of any kind. As a parameter, in PL/pgSQL, it has the columns of the row that the call gives: `label(u)` in
  `SELECT label(u) FROM users u`.
- `VARIADIC names TEXT[]` takes any number of arguments, `join('-', 'a', 'b')`, or one array, `join('-', VARIADIC a)`.
- `SECURITY DEFINER` lets it work with the [privileges](#roles-and-privileges) of its owner, and not of whoever calls
  it.
- `SET search_path = app` gives it a path of its own, and `SET timezone = 'UTC'` or `SET work_mem = '64MB'` another
  value of a [setting](CONFIGURATION.md) while it runs, for what it calls too. `SET LOCAL` in the function ends with
  it, and a plain `SET` there is for the whole session. `role`, `session_authorization` and the settings of a
  transaction cannot be set this way. A procedure with settings of its own cannot COMMIT.
- A function with the name of a [built-in one](#built-in-functions) can be made, and a warning says that a call still
  means the built-in one. In another schema than `public`, `app.round(x)` calls it.

#### Several functions with one name

Functions with one name have other types of parameters. A call takes the one that fits its arguments:

```sql
CREATE FUNCTION describe(value INTEGER) RETURNS TEXT LANGUAGE sql AS $$ SELECT 'number ' || value $$;
CREATE FUNCTION describe(value DATE) RETURNS TEXT LANGUAGE sql AS $$ SELECT 'day ' || value $$;

SELECT describe(5), describe(DATE '2026-01-01');
```

- It is chosen as in PostgreSQL: the one with exactly these types, or else the one that needs the fewest changes
  of them. If none fits, the call is the error `function describe(boolean) does not exist` (42883), and if several fit
  equally well, `function describe(unknown) is not unique` (42725). A cast such as `'5'::integer` settles it.
- The parameters behind OUT and the result make no difference. CREATE OR REPLACE changes the one with the same types,
  and makes another one if there is none.
- ALTER, DROP, COMMENT and GRANT need the types, as in `DROP FUNCTION describe(DATE)`, if there are several.
- A trigger calls the one without parameters.
- If several schemas of `search_path` have functions with the name, only those of the first schema count.
- What a view or a DEFAULT calls is chosen each time that it is read. So a function that somebody makes later and that
  fits better takes the place of the other.

#### Parameters of Any Type

`anyelement` is the type of the argument, whatever that is, and `anyarray` an array of the same type. The result can
have them too:

```sql
CREATE FUNCTION last_of(list anyarray) RETURNS anyelement LANGUAGE sql IMMUTABLE
AS 'SELECT list[array_upper(list, 1)]';

SELECT last_of(ARRAY[1, 2, 3]), last_of(ARRAY['a', 'b']);
```

- All arguments for `anyelement` have to have one type, and it is the one of the elements of `anyarray` and of the ends
  of `anyrange`. `first(1, 2.5)` is the error `function first(integer, numeric) does not exist`.
- Arguments for `anycompatible`, `anycompatiblearray` and `anycompatiblerange` can have several types, of which one
  takes the others: `first(1, 2.5)` works with a NUMERIC.
- `anynonarray` takes no array, and `anyenum` only the values of an ENUM.
- A text or a NULL alone has no type here: `last_of('{1,2}')` is an error, and `last_of('{1,2}'::int[])` works.
- In PL/pgSQL, `result list%TYPE` is a variable with the type of a parameter.
- A function with exactly the types of the arguments comes before one with `anyelement`.

#### In SQL

The body is a list of statements, and the first row of the last one gives the result. No row gives NULL. A
parameter is read by its name (`x`, or `function_name.x`) or by its number (`$1`). A column comes before a
parameter with the same name. An expression alone is a body too: `'x + 1'` is `'SELECT x + 1'`, and so is
`RETURN x + 1` without AS.

```sql
CREATE FUNCTION open_orders(customer INTEGER) RETURNS INTEGER LANGUAGE sql STABLE
AS 'SELECT count(*) FROM orders WHERE customer_id = customer AND paid IS NULL';

SELECT name, open_orders(id) FROM customers;
```

#### Functions with Many Rows

`RETURNS TABLE (...)` gives any number of rows with these columns, `RETURNS SETOF users` rows of a table or a view, and
`RETURNS SETOF text` single values. The function stands in FROM like a table, and can read the tables before it:

```sql
CREATE FUNCTION last_orders(customer INTEGER, wanted INTEGER DEFAULT 3)
RETURNS TABLE (order_id INTEGER, day DATE) LANGUAGE sql STABLE AS $$
  SELECT id, created FROM orders WHERE customer_id = customer ORDER BY created DESC LIMIT wanted
$$;

SELECT * FROM last_orders(7);
SELECT c.name, o.day FROM customers c, last_orders(c.id, 1) o;
```

In PL/pgSQL, `RETURN NEXT` gives one row, the one that the columns have at that moment, and `RETURN QUERY` the rows
of a query. Both can come more than once:

```sql
CREATE FUNCTION countdown(first INTEGER) RETURNS TABLE (n INTEGER, name TEXT) LANGUAGE plpgsql AS $$
BEGIN
  FOR i IN REVERSE first..1 LOOP
    n := i;
    name := 'number ' || i;
    RETURN NEXT;
  END LOOP;
  RETURN QUERY SELECT 0, 'liftoff';
END $$;

SELECT * FROM countdown(3);
```

- `OUT` parameters are columns too, for one row, or for many with `RETURNS SETOF record`. A call leaves them out:
  `f(a INTEGER, OUT low INTEGER, OUT high INTEGER)` is `SELECT * FROM f(1)`. A body in PL/pgSQL assigns them.
- In a SELECT list, `f(1)` is the row as one value, `(f(1)).low` a column of it, and `(f(1)).*` all of them.
- With `RETURNS SETOF record` and no OUT parameters, the query says which columns there are:
  `FROM f() AS t (id INTEGER, name TEXT)`.
- The function runs to its end, and keeps all of its rows until then. A condition outside of it uses no index inside,
  so give it what it needs as an argument.
- `DROP TABLE users` is an error as long as a function takes or gives rows of `users`. With CASCADE, the function goes
  too.
- `ALTER TABLE users RENAME TO accounts` changes the parameters and the result of the function too, but not its body.

#### PL/pgSQL

```sql
CREATE FUNCTION take_from_stock(item INTEGER, wanted INTEGER) RETURNS INTEGER LANGUAGE plpgsql AS $$
DECLARE
  there INTEGER;
BEGIN
  SELECT count INTO there FROM stock WHERE item_id = item FOR UPDATE;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'there is no item %', item USING ERRCODE = 'no_data_found';
  ELSIF there < wanted THEN
    RAISE EXCEPTION 'only % left', there;
  END IF;
  UPDATE stock SET count = count - wanted WHERE item_id = item;
  RETURN there - wanted;
END;
$$;
```

This is the language of PostgreSQL, with:

- Blocks with `DECLARE`: variables of all types, `CONSTANT`, `NOT NULL`, `DEFAULT`, `table.column%TYPE`,
  `table%ROWTYPE`, `record` and arrays, and `ALIAS FOR`.
- `:=`, `IF`, `CASE`, `LOOP`, `WHILE`, `FOR i IN 1..10`, `FOR row IN SELECT ...`, `FOREACH x IN ARRAY`,
  also with `SLICE 1` for the lists in an array and with a variable for each field of its rows, `EXIT` and `CONTINUE`.
- All statements of SQL, CALL too, with `INTO [STRICT]`, `PERFORM`, `FOUND` and `GET DIAGNOSTICS`.
- The answers of EXPLAIN and SHOW like those of a query: `SHOW work_mem INTO text`, `RETURN QUERY EXPLAIN ...`,
  `EXECUTE 'EXPLAIN (FORMAT JSON) ' || query INTO plan`.
- `EXECUTE format('...') USING ...` for SQL that is made when it runs.
- `EXCEPTION WHEN unique_violation THEN ...`, which takes back what the block has done, `SQLSTATE`, `SQLERRM` and
  `GET STACKED DIAGNOSTICS`.
- `RAISE` with its levels, parameters and options. psql and the drivers show a NOTICE, and so does the shell.
- `ASSERT`, `RETURN`, `RETURN NEXT`, `RETURN QUERY` and `RETURN QUERY EXECUTE`.

COMMIT and ROLLBACK stand in [procedures](#create-procedure) and in DO only.

#### Cursors in PL/pgSQL

`FOR row IN query LOOP` holds all rows in memory. A [cursor](#cursors) reads them one after the other:

```sql
CREATE TABLE payments (id INTEGER PRIMARY KEY, amount NUMERIC, state TEXT);

CREATE FUNCTION settle_payments(wanted TEXT) RETURNS NUMERIC LANGUAGE plpgsql AS $$
DECLARE
  open_ones CURSOR (own_state TEXT) FOR SELECT * FROM payments WHERE state = own_state FOR UPDATE;
  total NUMERIC := 0;
BEGIN
  FOR payment IN open_ones(wanted) LOOP
    total := total + payment.amount;
    UPDATE payments SET state = 'settled' WHERE CURRENT OF open_ones;
  END LOOP;
  RETURN total;
END $$;
```

- `name [[NO] SCROLL] CURSOR [(parameter type, ...)] FOR query` declares a cursor with its query. `OPEN name(1, 2)` or
  `OPEN name(parameter := 1)` begins to run it, and `FOR row IN name(1) LOOP` opens it, reads all rows and closes it.
- A variable of the type `refcursor` is the name of any cursor. `OPEN name [[NO] SCROLL] FOR query` opens one, and
  `OPEN name FOR EXECUTE text USING values` one for SQL that is made when it runs.
- `FETCH [direction FROM] name INTO variables` gives one row, or NULL behind the last one, and `FOUND` says which.
  `MOVE [direction FROM] name` and `CLOSE name` are there too.
- A variable that is NULL gets a new name with OPEN, such as `<unnamed portal 1>`.

A function that returns a `refcursor` leaves the cursor open for the program until the transaction ends. So one call can
give several results:

```sql
CREATE FUNCTION payments_with(wanted TEXT, result refcursor) RETURNS refcursor LANGUAGE plpgsql AS $$
BEGIN
  OPEN result FOR SELECT * FROM payments WHERE state = wanted ORDER BY id;
  RETURN result;
END $$;

BEGIN;
SELECT payments_with('settled', 'settled_ones');
FETCH 100 FROM settled_ones;
COMMIT;
```

- The rows are those of the time of OPEN. If the query changes something, or a statement that is changing rows calls
  the function, OPEN reads all of them at once.
- COMMIT and ROLLBACK in a procedure close its cursors, but a loop over one goes on with the rows that are left.

### DO

```text
DO $$ block $$;
```

Runs a block in PL/pgSQL once, without a name:

```sql
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM users WHERE name = 'admin') THEN
    INSERT INTO users (name) VALUES ('admin');
  END IF;
END $$;
```

COMMIT and ROLLBACK can stand in the block, as in a procedure.

### ALTER FUNCTION

```text
ALTER {FUNCTION | PROCEDURE | ROUTINE} name[(type, ...)] {
    RENAME TO new_name | SET SCHEMA schema_name | OWNER TO role_name |
    [IMMUTABLE | STABLE | VOLATILE] [STRICT | CALLED ON NULL INPUT] [SECURITY {INVOKER | DEFINER}]
    [SET setting {= | TO} value | SET setting FROM CURRENT | RESET setting | RESET ALL] ...
};
```

- A view, a DEFAULT, a CHECK, an index and a trigger go on calling a function with another name or schema. The body of
  another function has only the text that somebody wrote, so it asks for the old name.
- `PARALLEL SAFE`, `COST 100`, `ROWS 10` and `LEAKPROOF` are read and change nothing. `DEPENDS ON EXTENSION` is an
  error.

### DROP FUNCTION

```text
DROP {FUNCTION | PROCEDURE | ROUTINE} [IF EXISTS] name[(type, ...)], ... [CASCADE | RESTRICT];
```

### CREATE AGGREGATE

```text
CREATE [OR REPLACE] AGGREGATE name({[parameter] type, ... | *}) (
    SFUNC = function_name, STYPE = type
    [, INITCOND = 'text']
    [, FINALFUNC = function_name] [, FINALFUNC_EXTRA] [, FINALFUNC_MODIFY = {READ_ONLY | SHAREABLE | READ_WRITE}]
);

ALTER AGGREGATE name({type, ... | *}) {RENAME TO new_name | SET SCHEMA schema_name | OWNER TO role_name};

DROP AGGREGATE [IF EXISTS] name({type, ... | *}), ... [CASCADE | RESTRICT];
```

An aggregate that calls other functions. SFUNC gets the state so far and the arguments of a row, and gives the next
state. STYPE is the type of the state, INITCOND the text of the first one, and FINALFUNC makes the result of the last
one:

```sql
CREATE FUNCTION add_product(state NUMERIC, price NUMERIC, amount INTEGER) RETURNS NUMERIC
LANGUAGE sql IMMUTABLE AS 'SELECT state + price * amount';

CREATE AGGREGATE total_of(NUMERIC, INTEGER) (SFUNC = add_product, STYPE = NUMERIC, INITCOND = '0');

SELECT total_of(price, amount) FROM (VALUES (2.5, 4), (10, 1)) AS lines (price, amount);
```

- It works wherever an aggregate does: with GROUP BY, DISTINCT, ORDER BY, FILTER and OVER.
- Without INITCOND the first state is NULL. If SFUNC is STRICT, rows with a NULL are left out, and then the first value
  is the first state.
- The functions have to take the types as they are, as in PostgreSQL. The types can be `anyelement` and its like.
- The functions behind the operators, such as `int4pl`, `float8larger`, `textcat` and `jsonb_concat`, can be an SFUNC.
- FINALFUNC_EXTRA gives FINALFUNC a NULL for each argument, so that it can tell their types.
- `COMBINEFUNC`, `SSPACE`, `PARALLEL`, `SORTOP` and the parts for moving frames are kept for a dump and change nothing.
- Ordered-set aggregates and a state of the type `internal` are errors.

### CREATE PROCEDURE

```text
CREATE [OR REPLACE] PROCEDURE procedure_name(
    [IN | OUT | INOUT | VARIADIC] [parameter] type [DEFAULT expression], ...
)
[LANGUAGE {sql | plpgsql}]
AS 'body';

CALL procedure_name([[parameter =>] argument, ...]);
```

A procedure is a function that gives no value and stands alone in a CALL. It can end the transaction and go on in
the next one, so a long piece of work does not hold back everybody who wants to change something:

```sql
CREATE PROCEDURE delete_old_events(days INTEGER, INOUT deleted INTEGER DEFAULT 0) LANGUAGE plpgsql AS $$
DECLARE
  part INTEGER;
BEGIN
  LOOP
    DELETE FROM events
    WHERE id IN (SELECT id FROM events WHERE created < now() - days * INTERVAL '1 day' LIMIT 1000);
    GET DIAGNOSTICS part = ROW_COUNT;
    EXIT WHEN part = 0;
    deleted := deleted + part;
    COMMIT;
  END LOOP;
END $$;

CALL delete_old_events(30);
```

- What a COMMIT has written stays when the procedure fails later. ROLLBACK takes back what came after the last COMMIT.
- COMMIT and ROLLBACK are the error 2D000 if the transaction is not that of the CALL: after BEGIN, behind another
  statement of the same message, in a function, a trigger or EXECUTE, and in a block with EXCEPTION. Its handlers can
  have them.
- `COMMIT AND CHAIN` keeps the isolation level for the next transaction.
- OUT and INOUT parameters are the columns of the row that CALL gives. OUT parameters have an argument too, whose value
  nobody reads: `CALL p(1, NULL)`. In PL/pgSQL that is the variable which gets the value.
- A function and a procedure can have the same name if their types differ.

## Extensions

Some functions that PostgreSQL has in extensions are in the program too. They can be used after a CREATE
EXTENSION, so the first lines of many migrations work as they are.

```sql
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE accounts (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    email TEXT UNIQUE,
    password TEXT NOT NULL
);
INSERT INTO accounts (email, password)
VALUES ('kim@example.com', crypt('secret', gen_salt('bf', 8)));
SELECT id FROM accounts
WHERE email = 'kim@example.com' AND password = crypt('secret', password);
```

```text
CREATE EXTENSION [IF NOT EXISTS] name [WITH] [SCHEMA public] [VERSION version] [CASCADE];
ALTER EXTENSION name {UPDATE [TO version] | SET SCHEMA public};
DROP EXTENSION [IF EXISTS] name [, ...] [CASCADE | RESTRICT];
```

`pg_available_extensions` lists them: `uuid-ossp`, `pgcrypto`, `pg_trgm`, `citext`, `unaccent`, `btree_gin`,
`btree_gist`, `hstore`, `pg_stat_statements`, `vector`, [`moddatetime`](#triggers-without-a-function-of-your-own), and
`plpgsql`, which is always there. Any other one is an error (`0A000`).
`gen_random_uuid()` needs no extension. DROP EXTENSION refuses while a column, a default, an index, a view or a
constraint uses its type or one of its functions or operators, and with CASCADE it drops those too.

### uuid-ossp

| Function | Description |
|----------|-------------|
| `uuid_generate_v4()` | Random, as `gen_random_uuid()` |
| `uuid_generate_v1()`, `uuid_generate_v1mc()` | From the time and a number of the session. That number is random: no UUID shows the address of the network card |
| `uuid_generate_v3(namespace, name)`, `uuid_generate_v5(namespace, name)` | From the MD5 or SHA-1 of a name, so always the same |
| `uuid_nil()`, `uuid_ns_dns()`, `uuid_ns_url()`, `uuid_ns_oid()`, `uuid_ns_x500()` | Fixed ones, the last four as namespaces |

### pgcrypto

| Function | Description |
|----------|-------------|
| `digest(data, algorithm)` | A checksum as BYTEA: `md5`, `sha1`, `sha224`, `sha256`, `sha384`, `sha512` and `sha3-224` to `sha3-512` |
| `hmac(data, key, algorithm)` | The same with a key |
| `gen_salt(kind [, rounds])` | A salt for a new password: `bf`, which is bcrypt, with 4 to 31 rounds, or `md5` |
| `crypt(password, salt)` | The password as a hash. With that hash as the salt it checks a password |
| `encrypt(data, key, kind)`, `decrypt(data, key, kind)` | AES: `aes`, `aes-cbc`, `aes-ecb`, with `/pad:none` for data that fills its blocks |
| `encrypt_iv(data, key, iv, kind)`, `decrypt_iv(data, key, iv, kind)` | The same with a first vector. Without one it is 0 |
| `gen_random_bytes(count)` | Up to 1024 random bytes |

Each round more takes `crypt` twice as long, which is what protects a password: 6 is the default as in
PostgreSQL, and 10 to 12 is what most programs use today. Passwords with DES (`gen_salt('des')`) and the PGP
functions such as `pgp_sym_encrypt` are missing.

### pg_stat_statements

Which statements take the most time. As long as the database has the extension, Silica counts each statement of all
sessions. Statements that differ only in their constants count as one, with `$1`, `$2` and so on in their place.

```sql
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;

SELECT calls, round(total_exec_time) AS total_ms, mean_exec_time AS mean_ms, rows, query
FROM pg_stat_statements
ORDER BY total_exec_time DESC
LIMIT 10;
```

| Name | Description |
|------|-------------|
| `pg_stat_statements` | A view with the columns of version 1.10: `userid`, `dbid`, `queryid`, `query`, `calls`, `rows`, and `total_exec_time`, `min_exec_time`, `max_exec_time`, `mean_exec_time` and `stddev_exec_time` in milliseconds. The ones about plans, pages, the log and the compiler are 0 |
| `pg_stat_statements_info` | `stats_reset` is when the counting began, and `dealloc` how often there was no room for all |
| `pg_stat_statements_reset([userid, dbid, queryid])` | Begins again, for a role, for a statement, or for all. Only a superuser can |

The time is from the beginning of a statement until its last row has been read, with the time for its plan. A statement
that fails counts for nothing, and neither do those inside of functions. A role sees only the texts of its own
statements, and a superuser all of them. The password in `ALTER ROLE ... PASSWORD` is never there.

Unlike PostgreSQL, nothing has to be in `shared_preload_libraries`. The numbers are only in memory, so they are gone
when the server stops, and each server of a group has its own. There is room for 5000 statements and 16 MiB of text;
after that, the ones that are used least go first.

### pg_trgm

For texts that contain something, and for texts that are written almost the same. A trigram is a part of a word
with 3 characters: `cat` has `"  c"`, `" ca"`, `cat` and `"at "`. An index of them finds what LIKE looks for in the
middle of a text, which no other index can do.

```sql
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT);
CREATE INDEX customers_name ON customers USING GIN (name gin_trgm_ops);

SELECT id FROM customers WHERE name ILIKE '%smith%';
SELECT id FROM customers WHERE name ~* 'sm[iy]th';
SELECT id FROM customers WHERE name % 'jon smit' ORDER BY name <-> 'jon smit' LIMIT 5;
```

| Function | Description |
|----------|-------------|
| `similarity(a, b)` | How similar two texts are, from 0 to 1: the trigrams of both, divided by the ones of either |
| `word_similarity(a, b)` | How similar `a` is to the part of `b` that is most like it |
| `strict_word_similarity(a, b)` | The same for whole words of `b` |
| `show_trgm(text)` | The trigrams of a text. One with other letters than those of ASCII is shown as a number |
| `show_limit()`, `set_limit(limit)` | The setting `pg_trgm.similarity_threshold`, which `SET` can change too |

| Operator | Whether the texts are similar enough | Setting with the limit |
|----------|--------------------------------------|------------------------|
| `a % b` | `similarity` | `pg_trgm.similarity_threshold`, 0.3 |
| `a <% b`, `b %> a` | `word_similarity` | `pg_trgm.word_similarity_threshold`, 0.6 |
| `a <<% b`, `b %>> a` | `strict_word_similarity` | `pg_trgm.strict_word_similarity_threshold`, 0.5 |

`<->`, `<<->`, `<->>`, `<<<->` and `<->>>` give the distances, which are 1 minus these similarities.

An index with `gin_trgm_ops` or `gist_trgm_ops` helps with LIKE, ILIKE, `~`, `~*`, `=` and the operators of the
table above, also behind AND and OR and with `ANY (list)`. Both make the same index here.

- The index needs 3 characters in a row, or 2 with the start or the end of a word: `LIKE '%smi%'` and `LIKE 'sm%'`
  use it, and `LIKE '%sm%'` reads the whole table.
- A Korean word of 2 syllables has no trigram inside: `LIKE '%서울%'` reads the whole table, and `LIKE '서울%'`
  or `LIKE '%서울시%'` uses the index.
- `ORDER BY name <-> 'x' LIMIT 5` alone sorts all rows. With `name % 'x'` beside it, the index finds them first.
- With the extension in another schema (`SCHEMA ext`), only the functions need that schema in `search_path`. In
  PostgreSQL the operators and `gin_trgm_ops` do too.

### hstore

An `HSTORE` is a set of keys with values, all of them texts, in one column. A new schema is better off with
[JSONB](#json-types), which has numbers and lists too. The type is there for the programs that use it already:

```sql
CREATE EXTENSION IF NOT EXISTS hstore;
CREATE TABLE products (id INTEGER PRIMARY KEY, attributes HSTORE NOT NULL DEFAULT '');
INSERT INTO products VALUES (1, 'color=>red, size=>"10 cm"'), (2, hstore(ARRAY['color', 'blue', 'weight', NULL]));
CREATE INDEX products_attributes ON products USING GIN (attributes);

SELECT id, attributes -> 'color' AS color FROM products WHERE attributes ? 'size';
SELECT id FROM products WHERE attributes @> 'color=>red';
UPDATE products SET attributes = attributes || 'color=>green' WHERE id = 1;
UPDATE products SET attributes['size'] = '12 cm' WHERE id = 1;
SELECT key, count(*) FROM products, each(attributes) GROUP BY key;
```

Each key is there once, and its value can be NULL. Quotes around a key or a value are for blanks, commas, `=>`, and for
the text `"NULL"`; a backslash stands before a quote or a backslash inside of them.

| Operator | Description | Example |
|----------|-------------|---------|
| `h -> key`, `h[key]` | The value, or NULL | `'a=>1'::hstore -> 'a'` → 1 |
| `h -> keys` | The values of an array of keys | `'a=>1,b=>2'::hstore -> ARRAY['b','c']` → {2,NULL} |
| `h ? key`, `h ?& keys`, `h ?\| keys` | Whether it has the key, all of the keys, or one of them | `'a=>1'::hstore ? 'a'` → true |
| `a @> b`, `a <@ b` | Whether `a` has all pairs of `b`, and the other way around | `'a=>1,b=>2'::hstore @> 'a=>1'` → true |
| `a \|\| b` | Both, with the values of `b` for the keys of both | `'a=>1'::hstore \|\| 'b=>2'` → "a"=>"1", "b"=>"2" |
| `h - key`, `h - keys`, `a - b` | Without a key, some keys, or the pairs of `b` | `'a=>1,b=>2'::hstore - 'a'::text` → "b"=>"2" |
| `row #= h` | The row with the values of the fields that `h` has | `ROW(1,2) #= 'f1=>3'` → (3,2) |

| Function | Description |
|----------|-------------|
| `hstore(key, value)`, `hstore(keys, values)`, `hstore(pairs)`, `hstore(row)` | From a pair, from two arrays, from an array with keys and values by turns, or from a row |
| `akeys(h)`, `avals(h)`, `skeys(h)`, `svals(h)`, `each(h)` | The keys and the values, as arrays or as rows |
| `exist(h, key)`, `defined(h, key)` | Whether there is the key, and whether its value is not NULL too |
| `delete(h, key)`, `slice(h, keys)` | Without a key, a list of them, or the pairs of another one; and only some keys |
| `hstore_to_array(h)`, `hstore_to_matrix(h)` | An array with keys and values by turns, or with an array for each pair |
| `hstore_to_json(h)`, `hstore_to_jsonb(h)`, `h::json`, `h::jsonb` | An object with texts. With `_loose` at the end of the name, numbers and booleans are none |
| `populate_record(row, h)` | As `row #= h` |

A GIN index helps with `@>`, `?`, `?&` and `?|`. `USING gist` takes the statement and makes the same index as GIN. The
operators `#<#` and the like, `%%` and `%#`, and the options of `gist_hstore_ops` are missing.

### vector

The types and operators of [pgvector](https://github.com/pgvector/pgvector) 0.8, for the embeddings that a language
model makes of texts and pictures. What means something similar has numbers that are close to each other:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE documents (id BIGSERIAL PRIMARY KEY, title TEXT, embedding VECTOR(3));
INSERT INTO documents (title, embedding) VALUES ('Cats', '[1,2,3]'), ('Dogs', '[1,2,4]'), ('Taxes', '[9,0,1]');

SELECT title FROM documents ORDER BY embedding <=> '[1,2,3]' LIMIT 2;                         -- Cats, Dogs
SELECT title, 1 - (embedding <=> '[1,2,3]') AS similarity FROM documents ORDER BY similarity DESC;
SELECT avg(embedding) FROM documents;
```

| Type | Description |
|------|-------------|
| `VECTOR(n)`, `VECTOR` | `n` numbers with the precision of a REAL, up to 16000. Without `n`, each row can have another number of them |
| `HALFVEC(n)`, `HALFVEC` | The same with 2 bytes for each number, which is enough for most embeddings and half as large |

A vector comes from a text such as `'[1,2,3]'` or from an array: `ARRAY[1,2,3]::vector`. `embedding::real[]` is the way
back. NaN and Infinity are errors.

| Operator | Function | Distance |
|----------|----------|----------|
| `a <-> b` | `l2_distance(a, b)` | Of two points: `sqrt((a1 - b1)^2 + ...)` |
| `a <=> b` | `cosine_distance(a, b)` | 1 minus the cosine of the angle, from 0 to 2. NaN if one of them is only 0 |
| `a <#> b` | `-inner_product(a, b)` | The negative of `a1 * b1 + ...`, so that the smallest is the best here too |
| `a <+> b` | `l1_distance(a, b)` | `abs(a1 - b1) + ...` |

`+`, `-` and `*` work on each number, and `||` puts one vector behind another. `vector_dims(a)` is how many numbers
there are, `vector_norm(a)` or `l2_norm(a)` the length, `l2_normalize(a)` the same direction with the length 1, and
`subvector(a, start, count)` a part. `sum` and `avg` are there too.

**Indexes.** Without an index, Silica reads all rows and gives the exact answer, in about 35 ms for 100,000 vectors with
128 numbers and 200 ms for 50,000 with 384. That is fine for thousands of rows, or behind a condition that has an index
of its own: `WHERE user_id = 5 ORDER BY embedding <=> $1 LIMIT 10`. For more rows there is HNSW:

```sql
CREATE INDEX ON documents USING hnsw (embedding vector_cosine_ops);
SELECT title FROM documents ORDER BY embedding <=> '[1,2,3]' LIMIT 2;
```

| Operator class | For |
|----------------|-----|
| `vector_cosine_ops`, `halfvec_cosine_ops` | `<=>`, the one for most embeddings |
| `vector_l2_ops`, `halfvec_l2_ops` | `<->` |
| `vector_ip_ops`, `halfvec_ip_ops` | `<#>` |
| `vector_l1_ops`, `halfvec_l1_ops` | `<+>` |

- The index finds the nearest rows in about a millisecond, but **it can miss one**, the more so if the vectors have
  nothing in common: for 50,000 that were like embeddings, it found all of the ten nearest ones, and for as many random
  ones 6 of 10. `SET hnsw.ef_search = 200`, which is 40, makes it look further, and the answers better and slower. The
  distances themselves are exact.
- A query uses it if it has `ORDER BY column <=> value LIMIT n`, with the operator of the class, and if this is less
  work than to read all rows. [EXPLAIN](#explain) shows it. `ORDER BY cosine_distance(embedding, $1)` is the way to
  the exact answer.
- A condition beside it is no problem: `WHERE lang = 'ko' ORDER BY ... LIMIT 10` gives 10 rows if there are so many.
  The index looks further until it has them, and if that is as much work as to read the table, Silica does that. In
  pgvector this needs `hnsw.iterative_scan`, which changes nothing here. `hnsw.max_scan_tuples` is how far the index
  looks.
- `WITH (m = 16, ef_construction = 64)` are the usual options: to how many others each vector leads, and how well
  these are chosen. More of both make an index that misses less, and takes longer to make and to change.
- The entries have one byte for each number, so an index is a fourth as large as the vectors. Making one for 50,000
  vectors with 384 numbers takes 7 seconds, as long as it fits into [`maintenance_work_mem`](CONFIGURATION.md#settings-with-an-effect).
  If it does not, a notice says so and it takes many times as long. An INSERT of one row takes one or two milliseconds
  more.
- It takes one column of up to 2000 numbers, or 4000 of a HALFVEC: `((embedding::halfvec(3072)) halfvec_cosine_ops)`
  is for more. An index on a partitioned table is only a name, and so is every `USING ivfflat`. Silica reads all rows
  there, and a notice says so.

The type `sparsevec`, `binary_quantize` and the distances of [bits](#bit-strings) are missing.

### citext

A `CITEXT` is a TEXT in which case does not count. It keeps the letters as they were written:

```sql
CREATE EXTENSION IF NOT EXISTS citext;
CREATE TABLE members (id INTEGER PRIMARY KEY, email CITEXT NOT NULL UNIQUE);
INSERT INTO members VALUES (1, 'Kim@Example.com');

SELECT email FROM members WHERE email = 'kim@example.com';  -- Kim@Example.com
SELECT id FROM members WHERE email LIKE 'KIM@%';            -- 1
```

So a second `KIM@example.com` is a duplicate, and `=`, `<`, IN, ORDER BY, GROUP BY, DISTINCT, joins, indexes and
foreign keys see no case. The same is true for LIKE, `~` and the functions `replace`, `split_part`, `strpos`,
`translate`, `regexp_match`, `regexp_matches`, `regexp_replace`, `regexp_split_to_array` and
`regexp_split_to_table`. The flag `c` of the last five makes case count.

- Beside a value that is a TEXT for sure, such as a column with that type or `'kim'::text`, both are compared as
  texts, in which case counts. A text in quotes alone and a parameter are read as a CITEXT.
- A client gets a TEXT, and `lower(email)` and `email || 'x'` give one.
- Letters beyond ASCII have a case too: `'ÉCOLE'` is equal to `'école'`. PostgreSQL knows these only with a locale
  such as `C.UTF-8`.
- A foreign key from a CITEXT to a TEXT, or the other way round, is an error.
- With the extension in another schema (`SCHEMA ext`), the operators work without that schema in `search_path`. In
  PostgreSQL the comparison would silently see the case.
- The functions `citext()`, `citext_eq` and the others that PostgreSQL has for its operators are missing.

### unaccent

`unaccent(text)` gives a text without the accents of its letters: `Hôtel` becomes `Hotel`, `Æsir` becomes `AEsir`,
and `½` becomes `1/2`. The characters and what they become are those of PostgreSQL 16.

```sql
CREATE EXTENSION IF NOT EXISTS unaccent;
SELECT unaccent('Crème Brûlée');  -- Creme Brulee
SELECT id FROM customers WHERE unaccent(name) ILIKE unaccent('%josé%');
```

An index cannot have the function itself, as in PostgreSQL, but one that calls it:

```sql
CREATE FUNCTION plain_text(value TEXT) RETURNS TEXT LANGUAGE sql IMMUTABLE STRICT
AS $$ SELECT unaccent('public.unaccent', lower(value)) $$;
CREATE INDEX customers_plain_name ON customers (plain_text(name));
SELECT id FROM customers WHERE plain_text(name) = plain_text('José');
```

The first argument is the name of the dictionary, which can only be this one. Configurations of full-text search
cannot use it, because `CREATE TEXT SEARCH CONFIGURATION` is missing.

---

## Row Level Security

```text
ALTER TABLE table_name ENABLE ROW LEVEL SECURITY;

CREATE POLICY policy_name ON table_name
    [AS {PERMISSIVE | RESTRICTIVE}]
    [FOR {ALL | SELECT | INSERT | UPDATE | DELETE}]
    [TO {role_name | PUBLIC | CURRENT_USER} [, ...]]
    [USING (condition)]
    [WITH CHECK (condition)];

ALTER POLICY policy_name ON table_name RENAME TO new_name;
ALTER POLICY policy_name ON table_name
    [TO ...] [USING (condition)] [WITH CHECK (condition)];
```

USING says which rows a statement can see, change and delete. WITH CHECK says which rows it can
write, and is the condition of USING if it is left out. A statement passes over rows that it cannot
see. Writing a row that is not allowed is an error (`RlsPolicyViolation`).

- One of the permissive policies for the command has to hold, and each of the restrictive ones. Without
  a permissive policy, no row is allowed.
- UPDATE and DELETE need the SELECT policies too if they read the rows, as with WHERE or RETURNING.
- The policies count wherever a statement names the table, also in a join, a subquery or a view.
- A condition can ask other tables. A policy that asks its own table is an error when it is used. A role needs the
  right to read these tables, but not to use their schemas.
- As a view, a policy keeps the tables and columns that it has found when it was made, and follows them to another name.
  They can be dropped only with `CASCADE`, which drops the policy too. A table without policies whose row security is on
  shows no rows.
- `TO` names the [roles](#roles-and-privileges) for which a policy counts, and with each the roles that belong to it.
  Without it, a policy is for everybody. In a view, the owner of the view counts, and not the one who reads it, unless
  the view has `security_invoker`.
- **The policies hold for a superuser and for the owner of the table too**, whom PostgreSQL lets see all rows. For a
  superuser, those of all roles count. So `FORCE ROW LEVEL SECURITY` and `NO FORCE` change nothing.
- After `SET row_security = off`, a superuser sees and writes all rows. Another role gets an error instead of a part of
  the rows. A role with `BYPASSRLS` always sees all.

A policy often asks for whom the connection works, which the application says in a
[setting](CONFIGURATION.md#the-statements) with a dot in its name:

```sql
CREATE TABLE notes (id INTEGER PRIMARY KEY, owner INTEGER, body TEXT);
ALTER TABLE notes ENABLE ROW LEVEL SECURITY;
CREATE POLICY own ON notes USING (owner = nullif(current_setting('app.user_id', true), '')::INTEGER);
BEGIN;
SELECT set_config('app.user_id', '5', true);
SELECT * FROM notes;
COMMIT;
```

```text
ALTER TABLE orders DISABLE ROW LEVEL SECURITY;
DROP POLICY [IF EXISTS] policy_name ON table_name;
```

## Roles and Privileges

A role may do what somebody has given it, and everything with what it has made. `current_user` is the role that has
logged in to a server with `--auth scram-sha-256`, or the one of `SET ROLE`. Every other session, so each one of the
library, of the shell and of a server without `--auth`, has the user `silica`, who is a superuser: **nothing is refused
there.**

```text
CREATE {ROLE | USER | GROUP} name [WITH] [option ...];
ALTER {ROLE | USER | GROUP} name {[WITH] option ... | RENAME TO new_name};
ALTER {ROLE | USER} {name | ALL} [IN DATABASE name]
    {SET setting {TO | =} {value | DEFAULT} | SET setting FROM CURRENT | RESET {setting | ALL}};
ALTER DATABASE name {SET ... | RESET ...};
DROP {ROLE | USER | GROUP} [IF EXISTS] name [, ...];

GRANT {privilege [(column, ...)] [, ...] | ALL} ON object [, ...]
    TO {role | PUBLIC} [, ...] [WITH GRANT OPTION];
REVOKE [GRANT OPTION FOR] {privilege [, ...] | ALL} ON object [, ...] FROM {role | PUBLIC} [, ...];

GRANT role [, ...] TO role [, ...] [WITH ADMIN OPTION];
REVOKE [ADMIN OPTION FOR] role [, ...] FROM role [, ...];

ALTER DEFAULT PRIVILEGES [FOR ROLE role] [IN SCHEMA schema]
    {GRANT ... ON kind TO ... | REVOKE ... ON kind FROM ...};

ALTER {TABLE | VIEW | SEQUENCE | FUNCTION | TYPE | SCHEMA | ...} name OWNER TO role;
REASSIGN OWNED BY role [, ...] TO role;
DROP OWNED BY role [, ...] [CASCADE];
```

```sql
CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT);
CREATE ROLE reader;
CREATE USER app WITH PASSWORD 'secret' IN ROLE reader;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO reader;
GRANT UPDATE (status) ON orders TO app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO reader;
SELECT has_table_privilege('app', 'orders', 'SELECT');
SET ROLE app;
UPDATE orders SET status = 'paid' WHERE id = 1;
RESET ROLE;
```

A statement without the privilege is the error of PostgreSQL, `permission denied for table orders` or `must be owner of
table orders`, with the SQLSTATE 42501.

- An object is a table or a view with or without `TABLE`, `SEQUENCE`, `FUNCTION`, `PROCEDURE`, `ROUTINE`, `TYPE`,
  `DOMAIN`, `SCHEMA`, `DATABASE`, `LANGUAGE`, `TABLESPACE`, or `ALL TABLES IN SCHEMA` and the same for sequences and
  functions. The object and the roles have to be there. The database has whatever name the statement gives it.
- The options of a role are `LOGIN`, `SUPERUSER`, `CREATEDB`, `CREATEROLE`, `INHERIT`, `REPLICATION` and `BYPASSRLS`,
  each also with `NO` before it, `CONNECTION LIMIT`, `PASSWORD`, `VALID UNTIL`, `IN ROLE`, `ROLE` and `ADMIN`. CREATE
  USER gives `LOGIN`.
- A server with `--auth scram-sha-256` lets a client in as a role with `LOGIN` and a password whose `VALID UNTIL` is
  not over, and as many at once as `CONNECTION LIMIT` says. The file has no password, but a text from which one can
  tell whether somebody knows it, the same as `pg_authid` of PostgreSQL has. `PASSWORD` takes such a text too. A
  password cannot have characters such as `²` or an accent apart from its letter, which clients replace.
- `ALTER ROLE silica PASSWORD '...'` gives one to the user that every database has. Nothing else about that user can
  change but its settings. The options that it has can be named, as `pg_dumpall` does.
- `ALTER ROLE ... SET` and `ALTER DATABASE ... SET` keep a setting for the sessions that begin later, see
  [Configuration](CONFIGURATION.md#the-statements). A role may change its own, the owner those of the database, and
  only a superuser those of `ALL` and those with a dot in their names.
- Every database has the roles of PostgreSQL that GRANT can give to others, as in `GRANT pg_read_all_data TO reports`.
  `pg_read_all_data` reads all tables, views and sequences, and `pg_write_all_data` writes them, wherever a policy lets
  it. `pg_monitor` and `pg_read_all_stats` see what the other sessions do, in `pg_stat_activity` and
  `pg_stat_statements`. `pg_signal_backend` stops them, but for those of a superuser. `pg_read_server_files` and
  `pg_write_server_files` are for COPY with a file on the server. The others, such as `pg_checkpoint`, are only there to
  be named. None of them can log in, change or go away.
- The indexes of a table and the sequences of its columns have its owner, and get a new one together with it.
- A role that something still names, or that something belongs to, cannot be dropped. `REASSIGN OWNED` gives all that
  belongs to it to another role. `DROP OWNED` drops it, and takes all that GRANT has given the role.
- `SET ROLE` takes a role that the user of the session belongs to, and a superuser any. `RESET ROLE` and `SET ROLE NONE`
  go back. Only a superuser can take another user with `SET SESSION AUTHORIZATION`.

**What needs what:**

| To | A role needs |
|---|---|
| Read a table, a view or some of its columns | `SELECT` on it, or on all columns that the statement names, wherever it does. `count(*)` needs it for one column |
| Write rows | `INSERT`, `UPDATE`, `DELETE` or `TRUNCATE`, and `SELECT` for what WHERE, RETURNING or an expression reads. `FOR UPDATE` needs `UPDATE`, `ON CONFLICT DO UPDATE` too |
| Name something in a schema | `USAGE` on the schema |
| Make something | `CREATE` on the schema. **Nobody has it for `public` without a GRANT**, as since PostgreSQL 15. `CREATE SCHEMA` needs `CREATE` on the database |
| Change or drop something, COMMENT, CREATE INDEX | To be its owner, or a member of the owner. A policy and a trigger belong to their table, which needs `TRIGGER` for a new trigger, and a foreign key `REFERENCES` on the other table |
| Call a function | `EXECUTE`, which everybody has until somebody takes it from `PUBLIC` |
| `nextval`, `currval`, `setval` | `USAGE`, `SELECT` or `UPDATE` on the sequence. A `SERIAL` column needs it too, `GENERATED AS IDENTITY` does not |
| Make and change roles | `CREATEROLE`, and `ADMIN` on the other role. Only a superuser makes superusers |
| COPY with a file on the server | To belong to `pg_read_server_files` or `pg_write_server_files` |
| `RAFT ADD` and `RAFT REMOVE`, some extensions | To be a superuser |
| Stop another session, or see its query | To belong to its role, or to `pg_signal_backend` or `pg_read_all_stats` |
| Connect | `CONNECT` on the database, which everybody has at first |

- A view reads its tables with the privileges of its owner, or with [`security_invoker`](#create-view) with those of
  the user of the statement, and a function works with those of whoever calls it. So a
  view can show some columns and rows of a table that the user cannot read. A function can do more than whoever calls it
  if it has `SECURITY DEFINER`: then it works with the privileges of its owner, who is the `current_user` in it.
  Take `EXECUTE` from `PUBLIC` if not everybody may call it, and give it a `SET search_path` of its own.
- The functions in a materialized view and in an index work with the privileges of the owner of the table, whoever says
  REFRESH or REINDEX.
- A foreign key looks at the other table and changes its rows whatever the user may do there. The function of a trigger
  works with the privileges of whoever writes the row.
- An error does not show the values of a row that the user could not read.

What differs from PostgreSQL:

- Nobody notes who has given a privilege. So only the owner and a superuser can revoke one, and not somebody who has it
  `WITH GRANT OPTION`. In a list, all come from the owner.
- Whoever makes a role is a full member of it, and not only somebody who can hand it on.
- A query of WITH that nobody reads needs its privileges too.
- The views of `information_schema` have all tables, not only those that the user has a privilege for.

| Function | What it gives |
|---|---|
| `has_table_privilege([role,] table, 'SELECT')` | Whether a role may do something, by itself, as a member of another one or as everybody. A role with SUPERUSER may do everything |
| `has_column_privilege`, `has_any_column_privilege`, `has_schema_privilege`, `has_function_privilege`, `has_sequence_privilege`, `has_type_privilege`, `has_database_privilege`, `has_language_privilege`, `has_tablespace_privilege` | The same for other objects |
| `pg_has_role([role,] role, 'MEMBER')` | Whether a role belongs to another one |
| `aclexplode(relacl)`, in FROM | A row for each privilege in a list of `pg_class` and its like |
| `acldefault('r', relowner)` | The list that an object has without a GRANT |
| `pg_get_userbyid(relowner)`, `relowner::regrole` | The name of an owner |

## System Catalog

The tables of `pg_catalog` say which tables, columns, indexes, constraints, types and functions a
database has. psql, drivers, ORMs and tools for migrations read them. They have the columns and the
answers of PostgreSQL:

```sql
-- The columns of a table
SELECT attname, format_type(atttypid, atttypmod), attnotnull
FROM pg_attribute
WHERE attrelid = 'users'::regclass AND attnum > 0
ORDER BY attnum;

-- The tables without an index
SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND NOT hasindexes;
```

Nothing of it is stored, and nobody can change it other than with CREATE, ALTER and DROP. A transaction
sees its own changes there.

| Tables and views | |
|---|---|
| `pg_class`, `pg_attribute`, `pg_attrdef`, `pg_tables`, `pg_views`, `pg_description` | Tables, views, indexes, sequences, their columns, and what COMMENT says about them |
| `pg_index`, `pg_indexes`, `pg_am`, `pg_opclass`, `pg_opfamily` | Indexes |
| `pg_partitioned_table`, `pg_inherits` | Partitions and the tables that they belong to |
| `pg_constraint`, `pg_trigger`, `pg_policy`, `pg_policies` | Constraints, triggers and policies |
| `pg_depend`, `pg_rewrite` | What needs what: a view its tables, a default its sequence, a CHECK its functions |
| `pg_sequence`, `pg_sequences` | Sequences |
| `pg_type`, `pg_enum`, `pg_proc`, `pg_language`, `pg_collation` | Types and functions |
| `pg_namespace`, `pg_database`, `pg_settings`, `pg_tablespace` | Schemas, the database and settings |
| `pg_roles`, `pg_user`, `pg_group`, `pg_auth_members`, `pg_default_acl`, `pg_init_privs` | [Roles and privileges](#roles-and-privileges) |
| `pg_authid`, `pg_shadow` | Roles with their stored passwords, only for a superuser |
| `pg_extension`, `pg_available_extensions` | [Extensions](#extensions) |
| `pg_timezone_names`, `pg_timezone_abbrevs` | [Time zones](#time-zones) |
| `pg_prepared_statements` | The statements of the session that have a name, see [PREPARE](#prepare-and-execute) |
| `pg_cursors` | The [cursors](#cursors) of the session |
| `pg_stat_activity` | What each session does, see the [Operations Guide](OPERATIONS_GUIDE.md#1-connection-monitoring-pg_stat_activity) |
| `pg_stats` | What [ANALYZE](#vacuum-analyze-cluster-and-checkpoint) has found out |
| `pg_file_settings` | The lines of [`silica.conf`](CONFIGURATION.md#the-file-silicaconf), for a superuser |
| `pg_stat_user_tables`, `pg_stat_xact_user_tables`, `pg_stat_user_indexes`, `pg_stat_database`, `pg_stat_archiver`, `pg_stat_bgwriter` | What statements have read and changed, see the [Operations Guide](OPERATIONS_GUIDE.md#4-what-is-used) |
| `pg_stat_replication`, `pg_stat_wal_receiver` | The servers of a group, see [Three Servers](THREE_SERVERS.md#watching-the-servers) |
| `pg_locks` | Who changes something and who waits for that, and the [advisory locks](#advisory-locks) |

Others, such as `pg_publication`, are there and have no rows. The number of a table comes from its
name, so it is another one after a RENAME. The built-in functions have the numbers of PostgreSQL in `pg_proc`, a line
for each list of arguments.

The views of `information_schema` say much of the same in the words of the SQL standard, which other databases
have too:

```sql
SELECT table_name FROM information_schema.tables WHERE table_schema = 'public';

SELECT column_name, data_type, is_nullable, column_default
FROM information_schema.columns
WHERE table_schema = 'public' AND table_name = 'users'
ORDER BY ordinal_position;
```

| Views of `information_schema` | |
|---|---|
| `tables`, `columns`, `views`, `column_udt_usage`, `element_types` | Tables, views and their columns |
| `table_constraints`, `key_column_usage`, `referential_constraints`, `check_constraints`, `constraint_column_usage`, `constraint_table_usage` | Constraints. A NOT NULL is one of `check_constraints` |
| `sequences`, `routines`, `parameters`, `triggers` | Sequences, functions and triggers |
| `schemata`, `information_schema_catalog_name`, `enabled_roles` | Schemas, the database and roles |
| `table_privileges`, `column_privileges`, `routine_privileges`, `usage_privileges`, `role_table_grants` and its like, `applicable_roles` | What [GRANT](#roles-and-privileges) has given |

`'users'::regclass` is the number of a table, and shows its name. `regtype`, `regproc`, `regprocedure`,
`regnamespace` and `regrole` do the same for other things. `to_regclass('users')` and its like give NULL
and no error if there is no such thing.

These are types for columns, parameters and variables too. JSON and a text column get the name:

```sql
CREATE TABLE users (id SERIAL PRIMARY KEY, name TEXT);
CREATE TABLE audited (relation REGCLASS PRIMARY KEY, since DATE DEFAULT CURRENT_DATE);
INSERT INTO audited (relation) VALUES ('users');
SELECT relation, relation::oid, to_jsonb(audited) FROM audited;
```

The number comes from the name here. So it is another one after `ALTER TABLE ... RENAME`, and a REGCLASS that was kept
before shows its number then.

| Function | What it gives |
|---|---|
| `format_type(type, limits)`, `pg_typeof(value)` | The name of a type |
| `pg_get_constraintdef(oid)`, `pg_get_indexdef(oid)`, `pg_get_viewdef(oid)`, `pg_get_functiondef(oid)`, `pg_get_triggerdef(oid)`, `pg_get_expr(text, oid)` | The SQL of something |
| `obj_description(oid, 'pg_class')`, `col_description(oid, number)` | What COMMENT has said |
| `current_schema()`, `current_schemas(all)` | Where something new goes, and the schemas of the search path |
| `pg_table_is_visible(oid)`, `pg_type_is_visible(oid)`, `pg_function_is_visible(oid)` | Whether the search path finds something without its schema |
| `to_regclass('app.users')`, `to_regtype('app.mood')` | The number of something, or NULL if it is not there |
| `pg_table_size(table)`, `pg_indexes_size(table)`, `pg_total_relation_size(table)`, `pg_size_pretty(bytes)` | How large something is in the file |
| `pg_tablespace_size(name)`, `pg_relation_filepath(table)` | How large the whole file is, and its name |
| `pg_input_is_valid('2024-02-30', 'date')` | Whether a type takes a text, without an error if not |
| `pg_input_error_info(text, type)`, in FROM | The `message`, `detail`, `hint` and `sql_error_code` of that error, or NULLs |
| `SYSTEM_USER` | How the client has shown who it is, such as `scram-sha-256:ann`. NULL if nobody has asked |
| `pg_size_bytes(text)` | A size such as `1.5 GB` as a number of bytes |

The texts of these functions, the `pg_get_...`, name what the search path of the session does not find with its
schema: `users` is `public.users` after `SET search_path TO ''`, which is how `pg_dump` asks.

The shell has `.tables`, `.schema` and `.indexes` too.

### Places in the Log

The type `pg_lsn` is a place in the log of the database. Programs that watch a server or wait for another one use it:

```sql
SELECT pg_current_wal_lsn();                       -- 0/1A
SELECT pg_wal_lsn_diff('0/1A', '0/10');            -- 10, as '0/1A'::pg_lsn - '0/10'
```

**It counts commits**, or the records in the log of [three servers](THREE_SERVERS.md). PostgreSQL counts bytes, so what a
program shows as bytes is a number of commits here. A place can be compared, sorted and kept in a column, and a
number added to it.

| Function | What it gives |
|---|---|
| `pg_current_wal_lsn()`, `pg_current_wal_insert_lsn()`, `pg_current_wal_flush_lsn()` | The last commit. All three are the same. An error on a server that another one leads |
| `pg_last_wal_receive_lsn()`, `pg_last_wal_replay_lsn()` | What a server that another one leads has on its disk, and what its queries see. NULL elsewhere |
| `pg_last_xact_replay_timestamp()` | When that server has got the last commit, by its own clock |
| `pg_wal_lsn_diff(a, b)` | `a - b` as a NUMERIC |
| `pg_ls_waldir()`, in FROM | The `name`, `size` and `modification` of each file of the log |
| `pg_walfile_name(place)`, `pg_is_wal_replay_paused()`, `age(datfrozenxid)`, `mxid_age(datminmxid)` | Something for programs that ask. Files of the log have other names here, and no numbers run out |

### Settings

```sql
SHOW ALL;
SET lock_timeout = '2s';
RESET lock_timeout;
```

[Settings](CONFIGURATION.md) has the list of them. A few change what a session does, such as `lock_timeout`.
Most are there because drivers and dumps of PostgreSQL set them.

### Servers of a Group

Only on [servers that have the same database](THREE_SERVERS.md), and not in PostgreSQL:

```text
RAFT STATUS;
RAFT ADD 4=10.0.0.4:5433;
RAFT REMOVE 1;
```

---

## EXPLAIN

Shows how a statement finds its rows: which tables it reads as a whole, which indexes it uses, and in which order
it joins. The text is that of PostgreSQL, so the tools that draw or check plans can read it.

```sql
EXPLAIN SELECT * FROM users WHERE id = 5;
EXPLAIN ANALYZE SELECT u.name, count(*) FROM users u JOIN posts p ON p.user_id = u.id GROUP BY u.name;
EXPLAIN (ANALYZE, COSTS off, FORMAT json) DELETE FROM users WHERE id = 5;
EXPLAIN (VERBOSE) SELECT lower(name) FROM users ORDER BY 1;
```

```text
HashAggregate  (cost=10.22..11.02 rows=80 width=16) (actual time=0.061..0.062 rows=4 loops=1)
  Group Key: u.name
  ->  Nested Loop  (cost=0.56..10.02 rows=80 width=80) (actual time=0.021..0.048 rows=80 loops=1)
        ->  Index Scan using users_pkey on users u  (cost=0.28..0.69 rows=4 width=40) (actual time=...)
              Index Cond: (id < 5)
        ->  Index Scan using posts_user on posts p  (cost=0.28..2.33 rows=20 width=40) (actual time=...)
              Index Cond: (user_id = u.id)
Planning Time: 0.113 ms
Execution Time: 0.094 ms
```

Rows go from the innermost lines to the first one. `Index Cond` is what an index looks for, and `Filter` is what is
checked for each row that is read, so a large `Rows Removed by Filter` asks for an index. The costs are guesses for
comparing plans, in no unit of time.

| Option | |
|---|---|
| `ANALYZE` | Runs the statement, and shows for each step the time, the rows and how often it began. A DELETE deletes: put it between BEGIN and ROLLBACK to look at it. `rows` and `time` are those of one `loop`. |
| `VERBOSE` | Shows the columns that each step gives, and the schemas. |
| `COSTS off` | Leaves out the guesses. |
| `TIMING off` | ANALYZE counts the rows without looking at the clock for each of them. |
| `SUMMARY` | Shows the time for the plan, also without ANALYZE. |
| `FORMAT` | `text`, `json`, `yaml` or `xml`. |

`BUFFERS`, `WAL`, `SETTINGS` and `GENERIC_PLAN` are taken and show nothing. A statement can be a query, INSERT,
UPDATE, DELETE, MERGE, `CREATE TABLE ... AS`, `CREATE MATERIALIZED VIEW` or EXECUTE. EXPLAIN never makes the table of
the last ones, and ANALYZE refuses them.

What is not as in PostgreSQL: a view or a WITH query that is read once is a step of its own and not a part of the query
around it, `IN (SELECT ...)` is a `SubPlan` and not a join, a hash join has no line `Hash`, and a text such as `'a'` is
shown without `::text`. The statements in functions, and the time of triggers, are not shown.

---

## Limits

| Part of a statement | At most |
|---|---|
| Levels of parentheses, calls, operators and subqueries inside each other | 1000 |
| Tables in one FROM | 1000 |
| Queries put together with UNION, INTERSECT and EXCEPT | 1000 |
| Queries in one WITH | 1000 |
| Views that read each other | 100 |

`a + b + c` is two levels. A subquery takes a few of them. AND, OR, IN and VALUES take lists of any
length. A statement that goes over a limit is an error with SQLSTATE `54001`, also when two views read each
other in a circle after CREATE OR REPLACE VIEW.

---

## Coming from Another Database

What Silica does not know is an error, so most of what is different shows itself. This is what does not.

### From PostgreSQL

- **`INSERT INTO t VALUES (...)`** without the names of columns leaves out those that number themselves: with
  `t (id SERIAL, name TEXT)`, `VALUES ('a')` gives the name. PostgreSQL takes it for the `id`. With a value for each
  column it is the same. Name the columns, and nobody has to know.
- **Texts have the order of their bytes**, `COLLATE "C"`: `'B' < 'a'`, and `ä` comes after `z`. A database of PostgreSQL
  mostly has the order of a language. `ORDER BY lower(name)` is close to that for English.
- **REAL has all digits of a DOUBLE PRECISION**, so `0.1::REAL::DOUBLE PRECISION` is 0.1 and not 0.10000000149011612.
- **Keys count at the end of a statement**, so `UPDATE t SET id = id + 1` works. PostgreSQL looks at each row and
  fails, or not, by the order of the rows.
- **Rows have the order of their numbers** in a query without ORDER BY, also after an UPDATE. PostgreSQL moves changed
  rows to the end. Neither promises an order.
- **One transaction at a time can change something.** The changes of others wait for it, and fail after
  `lock_timeout`, 5 seconds, whichever tables they are for. See [Transaction Control](#transaction-control).
- **Policies hold for the owner of a table and for superusers too**, until `SET row_security = off`. See
  [Row Level Security](#row-level-security).
- **In a program and in the shell, a statement that fails does not end its transaction.** COMMIT keeps what the others
  did. The server does as PostgreSQL.
- **`X'41'`** is a BLOB, not a string of bits.
- **`ON CONFLICT DO UPDATE`** without columns is for any key.

What is missing in a part that is there stands at the end of that part, for example of [Partitions](#partitions),
[Views](#views) and [Functions](#functions).

### From SQLite

A type is a promise here: `'7'` goes into an INTEGER column as 7, and `'x'` is an error.

| In SQLite | Here |
|---|---|
| `INTEGER PRIMARY KEY` numbers the rows | `SERIAL PRIMARY KEY`, or `INTEGER PRIMARY KEY AUTOINCREMENT` |
| `INSERT OR REPLACE`, `INSERT OR IGNORE`, `REPLACE INTO` | `INSERT ... ON CONFLICT (id) DO UPDATE SET ...`, `ON CONFLICT DO NOTHING` |
| `1 / 0` is NULL | An error |
| `CAST('12abc' AS INTEGER)` is 12, and `CAST(9.99 AS INTEGER)` is 9 | An error, and 10 |
| `'abc' LIKE 'ABC'` is true | False. `ILIKE`, or a CITEXT column for `COLLATE NOCASE` |
| `WHERE n`, `active = 1` | `WHERE n <> 0`, `WHERE active` with a BOOLEAN |
| NULL comes first in ORDER BY | Last, or first with `NULLS FIRST` |
| `SELECT name, count(*) FROM t` takes any name | An error without `GROUP BY name` |
| `"abc"` is a text if no column has the name | Always a name. Texts have single quotes |
| `max(a, b)`, `ifnull`, `group_concat` | `greatest(a, b)`, `coalesce`, `string_agg` |
| `datetime('now')`, `strftime('%Y', t)` | `now()`, `to_char(t, 'YYYY')` or `extract(year FROM t)` |
| `instr(a, b)`, `hex(b)`, `printf` | `position(b IN a)`, `encode(b, 'hex')`, `format` |
| `rowid`, `sqlite_master`, `PRAGMA table_info(t)` | A key of your own, `information_schema.tables`, `.schema t` in the shell |
| `LIMIT 10, 20` | `LIMIT 20 OFFSET 10` |

These work as they are: `==`, `typeof(x)`, `?` for a parameter, `BLOB`, `X'41'`, columns without a type, `STRICT` and
`WITHOUT ROWID`, which change nothing, and `BEGIN IMMEDIATE`.

## Performance Tips

1. An index finds the rows of `=`, IN, `<`, `>`, BETWEEN, `LIKE 'abc%'` and IS NULL, and those that UNIQUE and foreign
   keys ask for. See [CREATE INDEX](#create-index-1). A GIN index does so for `@>`, `@@`, `@?`, `?`, `?&` and `?|`.
   ORDER BY with a LIMIT, `min` and `max` read the first rows of an index, also behind a GROUP BY or a DISTINCT of the
   same columns. A large OFFSET still counts all that it leaves out, so `WHERE id > 1234 ORDER BY id LIMIT 10` with the
   last `id` of the page before is the faster way through a long list.
2. A join on equal values reads each table once, also with a comma: `FROM a, b WHERE a.id = b.a_id`. If one
   side has few rows, an index on the column of the other one finds their matches. The values can be computed,
   as in `lower(a.name) = lower(b.name)`, but not by a function that is VOLATILE, which is what `CREATE FUNCTION`
   makes without IMMUTABLE or STABLE. A join without such an `=` compares every pair of rows. The same holds for
   `UPDATE ... FROM`, `DELETE ... USING` and MERGE.
3. A statement that a program prepares, with the library or with a driver, is parsed and planned once, until its tables
   change. EXECUTE does that each time.
4. Each commit waits for the disk, so put many INSERTs into one transaction.
5. [EXPLAIN](#explain) shows which index a statement uses, and `EXPLAIN ANALYZE` where its time goes.

---

## See Also

- [Getting Started](GETTING_STARTED.md)
