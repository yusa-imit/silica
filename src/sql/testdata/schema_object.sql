-- Tables, types, functions and sequences in schemas, and what the system says of them.
create schema app;
create schema "My App";
create type app.mood as enum ('a','b');
create domain app.pos as int check (value > 0);
create table app.users(id serial primary key, name text unique, m app.mood default 'a', p app.pos check (p < 100));
create table app.posts(id int primary key, u int references app.users(id), n int);
create table public.posts2(id int primary key, u int references app.users(id), n int);
create index on app.posts(n);
create index posts_u on app.posts(u) where n > 1;
create view app.v as select u.name, p.id from app.users u join app.posts p on p.u = u.id;
create sequence app.s;
create function app.f(x app.mood) returns app.mood language sql as 'select x';
create table "My App"."T b"(a int);
select 'app.users'::regclass, 'app.s'::regclass, '"My App"."T b"'::regclass;
--> app.users|app.s|"My App"."T b"
select 'foo.bar'::regclass;
--> ERROR 42P01: relation "foo.bar" does not exist
select 'app.nix'::regclass;
--> ERROR 42P01: relation "app.nix" does not exist
select to_regclass('foo.bar'), to_regclass('app.users'), to_regtype('app.mood'), to_regtype('foo.x'), to_regproc('app.f');
--> NULL|app.users|app.mood|NULL|app.f
select 'app.mood'::regtype, 'app.mood[]'::regtype, 'foo.mood'::regtype;
--> ERROR 3F000: schema "foo" does not exist
select 'app.mood'::regtype, 'app.mood[]'::regtype, 'app.users'::regtype;
--> app.mood|app.mood[]|app.users
select 'app.f'::regproc, 'app.f(app.mood)'::regprocedure, 'app'::regnamespace, '"My App"'::regnamespace;
--> app.f|app.f(app.mood)|app|"My App"
select format_type('app.mood'::regtype, null), pg_typeof('a'::app.mood);
--> app.mood|app.mood
select adrelid::regclass, pg_get_expr(adbin, adrelid) from pg_attrdef where adrelid = 'app.users'::regclass;
--> app.users|nextval('app.users_id_seq'::regclass)
--> app.users|'a'::app.mood
select pg_get_serial_sequence('app.users','id');
--> app.users_id_seq
select relname, pg_table_is_visible(oid) from pg_class where relnamespace = 'app'::regnamespace order by 1;
--> posts|f
--> posts_n_idx|f
--> posts_pkey|f
--> posts_u|f
--> s|f
--> users|f
--> users_id_seq|f
--> users_name_key|f
--> users_pkey|f
--> v|f
set search_path = app;
select 'app.users'::regclass, 'app.s'::regclass, 'app.mood'::regtype,'app.f(app.mood)'::regprocedure, 'posts2'::regclass;
--> ERROR 42P01: relation "posts2" does not exist
select 'app.users'::regclass, 'app.s'::regclass, 'app.mood'::regtype,'app.f(app.mood)'::regprocedure, 'public.posts2'::regclass;
--> users|s|mood|f(mood)|public.posts2
select pg_get_constraintdef(oid) from pg_constraint where conrelid='public.posts2'::regclass;
--> PRIMARY KEY (id)
--> FOREIGN KEY (u) REFERENCES users(id)
select pg_get_indexdef(indexrelid) from pg_index where indrelid::regclass::text ~ 'posts' order by 1;
--> CREATE INDEX posts_n_idx ON app.posts USING btree (n)
--> CREATE INDEX posts_u ON app.posts USING btree (u) WHERE (n > 1)
--> CREATE UNIQUE INDEX posts2_pkey ON public.posts2 USING btree (id)
--> CREATE UNIQUE INDEX posts_pkey ON app.posts USING btree (id)
select pg_get_expr(adbin, adrelid) from pg_attrdef where adrelid = 'app.users'::regclass;
--> nextval('users_id_seq'::regclass)
--> 'a'::mood
select pg_get_serial_sequence('users','id');
--> app.users_id_seq
select relname, pg_table_is_visible(oid) from pg_class where relnamespace in( 'app'::regnamespace,2200) order by 1;
--> posts|t
--> posts2|f
--> posts2_pkey|f
--> posts_n_idx|t
--> posts_pkey|t
--> posts_u|t
--> s|t
--> users|t
--> users_id_seq|t
--> users_name_key|t
--> users_pkey|t
--> v|t
set search_path=public;
insert into app.users(name) values ('a'),('a');
--> ERROR 23505: duplicate key value violates unique constraint "users_name_key"
insert into app.users(name,p) values ('c',-1);
--> ERROR 23514: value for domain app.pos violates check constraint "pos_check"
insert into app.users(name,p) values ('c',101);
--> ERROR 23514: new row for relation "users" violates check constraint "users_p_check"
insert into app.posts(id) values (null);
--> ERROR 23502: null value in column "id" of relation "posts" violates not-null constraint
insert into app.posts(id,u) values (1,77);
--> ERROR 23503: insert or update on table "posts" violates foreign key constraint "posts_u_fkey"
insert into app.users(name) values ('q');
insert into app.posts(id,u) values (1,(select max(id) from app.users));
delete from app.users;
--> ERROR 23503: update or delete on table "users" violates foreign key constraint "posts_u_fkey" on table "posts"
select * from app.nix;
--> ERROR 42P01: relation "app.nix" does not exist
select * from nix.nix;
--> ERROR 42P01: relation "nix.nix" does not exist
drop table app.nix;
--> ERROR 42P01: table "nix" does not exist
drop table nix.nix;
--> ERROR 3F000: schema "nix" does not exist
drop table if exists nix.nix;
--> NOTICE: schema "nix" does not exist, skipping
create table nix.t(a int);
--> ERROR 3F000: schema "nix" does not exist
drop table app.users;
--> ERROR 2BP01: cannot drop table app.users because other objects depend on it
drop type app.mood;
--> ERROR 2BP01: cannot drop type app.mood because other objects depend on it
drop schema app;
--> ERROR 2BP01: cannot drop schema app because other objects depend on it
drop schema app cascade;
--> NOTICE: drop cascades to 8 other objects
drop schema "My App" cascade;
--> NOTICE: drop cascades to table "My App"."T b"
create table own(id int primary key);
create table if not exists own(id int);
--> NOTICE: relation "own" already exists, skipping
create table if not exists own as select 1 as id;
--> NOTICE: relation "own" already exists, skipping
create index if not exists own_pkey on own(id);
--> NOTICE: relation "own_pkey" already exists, skipping
create sequence if not exists own;
--> NOTICE: relation "own" already exists, skipping
drop table if exists nix;
--> NOTICE: table "nix" does not exist, skipping
drop view if exists nix, public.nix;
--> NOTICE: view "nix" does not exist, skipping
--> NOTICE: view "nix" does not exist, skipping
drop index if exists nix;
--> NOTICE: index "nix" does not exist, skipping
drop sequence if exists nix, nix.nix;
--> NOTICE: sequence "nix" does not exist, skipping
--> NOTICE: schema "nix" does not exist, skipping
drop type if exists nix;
--> NOTICE: type "nix" does not exist, skipping
drop domain if exists nix;
--> NOTICE: type "nix" does not exist, skipping
alter table if exists nix add column a int;
--> NOTICE: relation "nix" does not exist, skipping
create view reader as select * from own;
create sequence steps;
create table needs(id int references own, n int default nextval('steps'));
drop table own cascade;
--> NOTICE: drop cascades to 2 other objects
drop sequence steps cascade;
--> NOTICE: drop cascades to default value for column n of table needs
select * from needs;
