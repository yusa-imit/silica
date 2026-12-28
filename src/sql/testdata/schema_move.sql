-- ALTER ... SET SCHEMA.
create schema app;
create schema b;
create table t(id serial primary key, m int unique);
create index ti on t(m);
create view v as select * from t;
create function f(x int) returns int language sql as 'select 1';
create type mood as enum('a');
create sequence s;
create table u(a mood, d int default nextval('s'));
alter table t set schema public;
alter table t set schema nix;
--> ERROR 3F000: schema "nix" does not exist
drop view v;
alter table t set schema app;
alter type mood set schema app;
alter sequence s set schema app;
alter sequence app.t_id_seq set schema b;
--> ERROR 0A000: cannot move an owned sequence into another schema
create table t(id int);
alter table t set schema app;
--> ERROR 42P07: relation "t" already exists in schema "app"
alter table app.t set schema public;
--> ERROR 42P07: relation "t" already exists in schema "public"
create sequence app.t_id_seq2;
create table if not exists app.t(a int);
--> NOTICE: relation "t" already exists, skipping
alter table if exists app.nix set schema public;
--> NOTICE: relation "nix" does not exist, skipping
select * from v;
--> ERROR 42P01: relation "v" does not exist
drop schema app;
--> ERROR 2BP01: cannot drop schema app because other objects depend on it
