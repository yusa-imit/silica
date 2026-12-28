-- What the texts of the catalog find that were made with another path.
create schema app;
create schema b;
-- unqualified in stored texts, made with another path
set search_path to app, b, public;
create type mood as enum ('sad','ok');
create domain nonneg as int check (value >= 0);
create sequence nums;
create table users(id serial primary key, name text not null, m mood default 'ok', n nonneg default 0, k int default nextval('nums'), unique(name));
create table b.orders(id int primary key, u int not null references users(id) on delete cascade, total numeric(8,2));
create function low(t text) returns text language sql immutable as 'select lower(t)';
create index on users (low(name));
create index part on users(name) where m = 'ok'::mood;
create table audit(at int, what text);
create function log() returns trigger language plpgsql as $$ begin insert into audit values (1, tg_table_schema || '.' || tg_table_name || ':' || new.name); return new; end $$;
create trigger tr after insert on users for each row execute function log();
create view v as select u.name, o.total, 'ok'::mood as m, low(u.name) l from users u left join orders o on o.u = u.id where u.m = 'ok';
alter table users add constraint c2 check (low(name) <> 'root');
alter table users add column gen text generated always as (low(name)) stored;
create policy p on users using (m = 'ok'::mood);
create view sub as select (select max(id) from users) mx, exists(select 1 from orders) e, name from users where id in (select u from orders union select id from users);
create view w as with users as (select 5 as id), z as (select * from users) select z.id from z;
insert into users(name) values ('Ann'),('Bob');
insert into orders values (1,1,10.5);
set search_path to public;
insert into app.users(name) values ('Cid') returning *;
--> ERROR 42P01: relation "audit" does not exist
insert into app.users(name) values ('ROOT');
--> ERROR 23514: new row for relation "users" violates check constraint "c2"
select * from app.v order by name;
--> Ann|10.50|ok|ann
--> Bob|NULL|ok|bob
select * from app.sub order by name;
--> 2|t|Ann
--> 2|t|Bob
select * from app.w;
--> 5
select * from app.audit;
--> 1|app.users:Ann
--> 1|app.users:Bob
select * from app.users where name = 'Ann';
--> 1|Ann|ok|0|1|ann
select * from app.users where app.low(name) = 'bob';
--> 2|Bob|ok|0|2|bob
update app.users set name = 'Dan' where users.id = 2 returning users.id, name;
--> 2|Dan
update app.users u set name = 'Dan2' from b.orders o where o.u = u.id;
update app.users set name = 'Dan3' where app.users.id = 2 returning app.users.name;
--> Dan3
delete from b.orders using app.users where orders.u = users.id;
delete from app.users where id = 3;
insert into app.users as x (id, name) values (1, 'zed') on conflict (id) do update set name = excluded.name || x.name returning *;
--> 1|zedDan2|ok|0|1|zeddan2
insert into app.users (id, name) values (1, 'zed2') on conflict on constraint users_pkey do update set name = excluded.name || users.name returning name;
--> zed2zedDan2
merge into app.users using (values (1,'m')) as s(id,n) on users.id = s.id when matched then update set name = s.n;
select name, m, n, k, gen from app.users order by id;
--> m|ok|0|1|m
--> Dan3|ok|0|2|dan3
insert into b.orders values (1, 1, 5);
select count(*) from b.orders;
--> 1
table app.audit;
--> 1|app.users:Ann
--> 1|app.users:Bob
select * from app.users u join b.orders o on u.id = o.u;
--> 1|m|ok|0|1|m|1|1|5.00
select users.id, orders.total from app.users join b.orders on users.id = orders.u;
--> 1|5.00
select row_to_json(users) from app.users where id = 1;
--> {"id":1,"name":"m","m":"ok","n":0,"k":1,"gen":"m"}
select users from app.users where id = 1;
--> (1,m,ok,0,1,m)
select (users).name from app.users where id = 1;
--> m
select app.users from app.users where id=1;
--> ERROR 42P01: missing FROM-clause entry for table "app"
create table app.like1 (like app.users including all);
create table b.child(id int primary key, x int references app.like1 on update cascade);
select conname, conrelid::regclass, confrelid::regclass from pg_constraint where contype = 'f' order by 1;
--> child_x_fkey|b.child|app.like1
--> orders_u_fkey|b.orders|app.users
create or replace function app.low(t text) returns text language sql immutable as 'select upper(t)';
select app.low('x');
--> X
select table_schema, table_name, table_type from information_schema.tables where table_schema in ('app','b','public') order by 1,2;
--> app|audit|BASE TABLE
--> app|like1|BASE TABLE
--> app|sub|VIEW
--> app|users|BASE TABLE
--> app|v|VIEW
--> app|w|VIEW
--> b|child|BASE TABLE
--> b|orders|BASE TABLE
select table_schema, table_name, column_name, udt_schema, udt_name, domain_schema, domain_name, column_default from information_schema.columns where table_schema = 'app' and table_name = 'users' order by ordinal_position;
--> app|users|id|pg_catalog|int4|NULL|NULL|nextval('app.users_id_seq'::regclass)
--> app|users|name|pg_catalog|text|NULL|NULL|NULL
--> app|users|m|app|mood|NULL|NULL|'ok'::app.mood
--> app|users|n|pg_catalog|int4|app|nonneg|0
--> app|users|k|pg_catalog|int4|NULL|NULL|nextval('app.nums'::regclass)
--> app|users|gen|pg_catalog|text|NULL|NULL|NULL
select constraint_schema, constraint_name, table_schema, table_name, constraint_type from information_schema.table_constraints where table_schema in ('app','b') and constraint_name not like '%not_null' order by 1,2,4;
--> app|c2|app|like1|CHECK
--> app|c2|app|users|CHECK
--> app|like1_name_key|app|like1|UNIQUE
--> app|like1_pkey|app|like1|PRIMARY KEY
--> app|users_name_key|app|users|UNIQUE
--> app|users_pkey|app|users|PRIMARY KEY
--> b|child_pkey|b|child|PRIMARY KEY
--> b|child_x_fkey|b|child|FOREIGN KEY
--> b|orders_pkey|b|orders|PRIMARY KEY
--> b|orders_u_fkey|b|orders|FOREIGN KEY
select constraint_schema, table_name, column_name, constraint_name from information_schema.key_column_usage where table_schema in ('app','b') order by 2,4;
--> b|child|id|child_pkey
--> b|child|x|child_x_fkey
--> app|like1|name|like1_name_key
--> app|like1|id|like1_pkey
--> b|orders|id|orders_pkey
--> b|orders|u|orders_u_fkey
--> app|users|name|users_name_key
--> app|users|id|users_pkey
select schema_name from information_schema.schemata where schema_name not like 'pg_t%' order by 1;
--> app
--> b
--> information_schema
--> pg_catalog
--> public
select schemaname, tablename from pg_tables where schemaname in ('app','b') order by 1,2;
--> app|audit
--> app|like1
--> app|users
--> b|child
--> b|orders
select schemaname, tablename, indexname, indexdef from pg_indexes where schemaname in ('app','b') order by 1,2,3;
--> app|like1|like1_low_idx|CREATE INDEX like1_low_idx ON app.like1 USING btree (app.low(name))
--> app|like1|like1_name_idx|CREATE INDEX like1_name_idx ON app.like1 USING btree (name) WHERE (m = 'ok'::app.mood)
--> app|like1|like1_name_key|CREATE UNIQUE INDEX like1_name_key ON app.like1 USING btree (name)
--> app|like1|like1_pkey|CREATE UNIQUE INDEX like1_pkey ON app.like1 USING btree (id)
--> app|users|part|CREATE INDEX part ON app.users USING btree (name) WHERE (m = 'ok'::app.mood)
--> app|users|users_low_idx|CREATE INDEX users_low_idx ON app.users USING btree (app.low(name))
--> app|users|users_name_key|CREATE UNIQUE INDEX users_name_key ON app.users USING btree (name)
--> app|users|users_pkey|CREATE UNIQUE INDEX users_pkey ON app.users USING btree (id)
--> b|child|child_pkey|CREATE UNIQUE INDEX child_pkey ON b.child USING btree (id)
--> b|orders|orders_pkey|CREATE UNIQUE INDEX orders_pkey ON b.orders USING btree (id)
select trigger_schema, trigger_name, event_object_schema, event_object_table, action_statement from information_schema.triggers;
--> app|tr|app|users|EXECUTE FUNCTION app.log()
select pg_get_triggerdef(oid) from pg_trigger where not tgisinternal;
--> CREATE TRIGGER tr AFTER INSERT ON app.users FOR EACH ROW EXECUTE FUNCTION app.log()
select routine_schema, routine_name from information_schema.routines where routine_schema = 'app' order by 2;
--> app|log
--> app|low
select sequence_schema, sequence_name from information_schema.sequences order by 1,2;
--> app|nums
--> app|users_id_seq
select schemaname, viewname from pg_views where schemaname='app' order by 1,2;
--> app|sub
--> app|v
--> app|w
drop view app.v;
drop table app.users;
--> ERROR 2BP01: cannot drop table app.users because other objects depend on it
drop table app.users cascade;
--> NOTICE: drop cascades to 3 other objects
drop type app.mood;
--> ERROR 2BP01: cannot drop type app.mood because other objects depend on it
