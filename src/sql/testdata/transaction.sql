create table t (a int);
SHOW transaction_deferrable;
--> off
BEGIN ISOLATION LEVEL REPEATABLE READ, READ WRITE, DEFERRABLE;
SHOW transaction_isolation;
--> repeatable read
SHOW transaction_read_only;
--> off
SHOW transaction_deferrable;
--> on
COMMIT AND CHAIN;
SHOW transaction_isolation;
--> repeatable read
SHOW transaction_read_only;
--> off
SHOW transaction_deferrable;
--> on
COMMIT;
SHOW transaction_isolation;
--> read committed
START TRANSACTION ISOLATION LEVEL SERIALIZABLE, READ ONLY;
SHOW transaction_isolation;
--> serializable
SHOW transaction_read_only;
--> on
ROLLBACK WORK AND CHAIN;
SHOW transaction_isolation;
--> serializable
SHOW transaction_read_only;
--> on
insert into t values (1);
--> ERROR 25006: cannot execute INSERT in a read-only transaction
ROLLBACK;
BEGIN;
insert into t values (2);
COMMIT AND CHAIN;
insert into t values (3);
ROLLBACK TRANSACTION AND CHAIN;
insert into t values (4);
COMMIT AND NO CHAIN;
COMMIT AND CHAIN;
--> ERROR 25P01: COMMIT AND CHAIN can only be used in transaction blocks
ROLLBACK AND CHAIN;
--> ERROR 25P01: ROLLBACK AND CHAIN can only be used in transaction blocks
END AND CHAIN;
--> ERROR 25P01: COMMIT AND CHAIN can only be used in transaction blocks
ABORT AND CHAIN;
--> ERROR 25P01: ROLLBACK AND CHAIN can only be used in transaction blocks
select * from t;
--> 2
--> 4
START TRANSACTION ISOLATION LEVEL REPEATABLE READ;
SAVEPOINT x;
SET TRANSACTION READ ONLY;
SHOW transaction_read_only;
--> on
rollback to x;
SHOW transaction_read_only;
--> off
SET TRANSACTION READ ONLY;
insert into t values (5);
--> ERROR 25006: cannot execute INSERT in a read-only transaction
rollback to x;
SET TRANSACTION READ ONLY;
release x;
SHOW transaction_read_only;
--> off
COMMIT;
begin;
select 1;
--> 1
set transaction isolation level serializable;
--> ERROR 25001: SET TRANSACTION ISOLATION LEVEL must be called before any query
rollback;
begin;
savepoint a;
set transaction isolation level serializable;
--> ERROR 25001: SET TRANSACTION ISOLATION LEVEL must not be called in a subtransaction
rollback;
begin read only;
savepoint s;
set transaction read write;
--> ERROR 25001: cannot set transaction read-write mode inside a read-only transaction
rollback;
begin;
select 1;
--> 1
set transaction read only;
set transaction read write;
--> ERROR 25001: transaction read-write mode must be set before any query
rollback;
begin;
select 1;
--> 1
set transaction deferrable;
--> ERROR 25001: SET TRANSACTION [NOT] DEFERRABLE must be called before any query
rollback;
begin;
savepoint a;
set transaction not deferrable;
--> ERROR 25001: SET TRANSACTION [NOT] DEFERRABLE cannot be called within a subtransaction
rollback;
set default_transaction_deferrable = on;
show transaction_deferrable;
--> on
begin;
show transaction_deferrable;
--> on
set transaction_deferrable = off;
show transaction_deferrable;
--> off
commit and chain;
show transaction_deferrable;
--> off
commit;
set session characteristics as transaction not deferrable;
show default_transaction_deferrable;
--> off
create view v as select 1 as a;
begin read only;
create table u (a int);
--> ERROR 25006: cannot execute CREATE TABLE in a read-only transaction
rollback;
begin read only;
select * from t for no key update;
--> ERROR 25006: cannot execute SELECT FOR NO KEY UPDATE in a read-only transaction
rollback;
begin read only;
create table u as select 1 as a;
--> ERROR 25006: cannot execute CREATE TABLE AS in a read-only transaction
rollback;
begin read only;
create materialized view u as select 1 as a;
--> ERROR 25006: cannot execute CREATE MATERIALIZED VIEW in a read-only transaction
rollback;
begin read only;
alter view v owner to current_user;
--> ERROR 25006: cannot execute ALTER VIEW in a read-only transaction
rollback;
begin read only;
drop view v;
--> ERROR 25006: cannot execute DROP VIEW in a read-only transaction
rollback;
begin read only;
create or replace view v as select 1 as a;
--> ERROR 25006: cannot execute CREATE VIEW in a read-only transaction
rollback;
begin read only;
refresh materialized view w;
--> ERROR 25006: cannot execute REFRESH MATERIALIZED VIEW in a read-only transaction
rollback;
begin read only;
prepare p as insert into t values (1);
execute p;
--> ERROR 25006: cannot execute INSERT in a read-only transaction
rollback;
select * from t;
--> 2
--> 4
