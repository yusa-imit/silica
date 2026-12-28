-- search_path, and what definitions keep of it.
CREATE SCHEMA app;
CREATE SCHEMA app;
--> ERROR 42P06: schema "app" already exists
CREATE SCHEMA IF NOT EXISTS app;
--> NOTICE: schema "app" already exists, skipping
CREATE SCHEMA pg_x;
--> ERROR 42939: unacceptable schema name "pg_x"
CREATE SCHEMA other AUTHORIZATION CURRENT_USER;
select current_schema(), current_schema, current_schemas(true), current_schemas(false);
--> public|public|{pg_catalog,public}|{public}
create table t(id int primary key, v text);
insert into t values (1,'public');
create table app.t(id int primary key, v text);
insert into app.t values (1,'app'),(2,'app2');
select * from t;
--> 1|public
select * from app.t;
--> 1|app
--> 2|app2
select * from public.t;
--> 1|public
select t.v, app.t.v from app.t;
--> app|app
--> app2|app2
select app.t.v from app.t;
--> app
--> app2
select t.* from app.t;
--> 1|app
--> 2|app2
select app.t.* from app.t order by app.t.id;
--> 1|app
--> 2|app2
select a.v, b.v from t a join app.t b using(id);
--> public|app
set search_path to app, public;
select current_schema(), current_schemas(true), current_schemas(false);
--> app|{pg_catalog,app,public}|{app,public}
select * from t order by id;
--> 1|app
--> 2|app2
select * from public.t;
--> 1|public
create table n(id serial primary key, t int references t(id), u text unique, check (u <> 'x'));
insert into n(t,u) values (1,'a') returning *;
--> 1|1|a
insert into n(t,u) values (9,'b');
--> ERROR 23503: insert or update on table "n" violates foreign key constraint "n_t_fkey"
insert into n(t,u) values (1,'a');
--> ERROR 23505: duplicate key value violates unique constraint "n_u_key"
insert into n(t,u) values (1,'x');
--> ERROR 23514: new row for relation "n" violates check constraint "n_u_check"
create view tv as select * from t;
create view tv2 as with t as (select 7 as id) select * from t;
create function cnt() returns bigint language sql as 'select count(*) from t';
create function cnt2() returns bigint language sql set search_path = public as 'select count(*) from t';
create function cnt3() returns bigint language plpgsql as $$ begin return (select count(*) from t); end $$;
create function cnt4() returns bigint language sql begin atomic select count(*) from t;
end;
select cnt(), cnt2(), cnt3(), cnt4();
--> 2|1|2|2
set search_path to public;
select app.cnt(), app.cnt2(), app.cnt3(), app.cnt4();
--> 1|1|1|2
select * from app.tv;
--> 1|app
--> 2|app2
select * from app.tv2;
--> 7
select * from n;
--> ERROR 42P01: relation "n" does not exist
select * from app.n;
--> 1|1|a
insert into app.n(t) values (2) returning id;
--> 5
select nextval('app.n_id_seq'), currval('app.n_id_seq'), lastval();
--> 6|6|6
select nextval('n_id_seq');
--> ERROR 42P01: relation "n_id_seq" does not exist
create sequence s;
create sequence app.s start 100;
create table d1(a int default nextval('s'), b int default nextval('app.s'));
insert into d1 default values returning *;
--> 1|100
set search_path to app;
create table d2(a int default nextval('s'), b int default nextval('public.s'), c int default nextval('s'::regclass));
insert into d2 default values returning *;
--> 101|2|102
insert into public.d1 default values returning *;
--> 3|103
select nextval('s'), setval('s', 200), currval('s');
--> 104|200|200
set search_path to public;
insert into app.d2 default values returning *;
--> 201|4|202
alter table app.d2 rename to d3;
alter table app.d3 rename column a to z;
alter table app.d3 add column e int unique;
alter table app.d3 add constraint ck check (z > 0);
alter index app.d3_e_key rename to ekey;
alter sequence app.s rename to s2;
insert into app.d3 default values returning *;
--> 203|5|204|NULL
create index on app.t(v);
create index iv on app.t(v);
drop index iv;
--> ERROR 42704: index "iv" does not exist
drop index app.iv;
truncate app.n;
comment on table app.t is 'the t';
comment on column app.t.v is 'the v';
comment on schema app is 'the app';
select obj_description('app.t'::regclass), col_description('app.t'::regclass, 2), obj_description('app'::regnamespace, 'pg_namespace');
--> the t|the v|the app
create type app.color as enum ('red','green');
create table c(x app.color default 'red', y app.color[]);
insert into c values ('green', '{red,green}') returning *;
--> green|{red,green}
select 'red'::app.color, 'red'::color;
--> ERROR 42704: type "color" does not exist
select x::text, y from c where x = 'green';
--> green|{red,green}
select enum_range(null::app.color);
--> {red,green}
create domain app.pos as int check (value > 0);
select 5::app.pos;
--> 5
select (-5)::app.pos;
--> ERROR 23514: value for domain app.pos violates check constraint "pos_check"
alter type app.color add value 'blue';
alter type app.color rename to colour;
select 'blue'::app.colour;
--> blue
drop schema other;
drop schema other;
--> ERROR 3F000: schema "other" does not exist
drop schema if exists other;
--> NOTICE: schema "other" does not exist, skipping
drop schema app;
--> ERROR 2BP01: cannot drop schema app because other objects depend on it
drop table app.t;
--> ERROR 2BP01: cannot drop table app.t because other objects depend on it
alter table c add column k int;
drop schema app cascade;
--> NOTICE: drop cascades to 15 other objects
select * from c;
--> NULL
drop schema public;
--> ERROR 2BP01: cannot drop schema public because other objects depend on it
set search_path to nix;
create table q(a int);
--> ERROR 3F000: no schema has been selected to create in
select 1 as x;
--> 1
select current_schema();
--> NULL
set search_path to '';
select current_schema();
--> NULL
select * from t;
--> ERROR 42P01: relation "t" does not exist
reset search_path;
select * from t;
--> 1|public
