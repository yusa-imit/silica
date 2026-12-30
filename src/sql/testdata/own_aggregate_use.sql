create type cc_pair as (a integer, b text);
create function cc_pair_step(cc_pair, integer) returns cc_pair language sql as $$ select $1 $$;
create aggregate cc_pairs(integer) (sfunc = cc_pair_step, stype = cc_pair);
select cc_pairs(x) from generate_series(1, 3) x;
--> NULL
create table cd_t (id integer, name text);
insert into cd_t values (1, 'a'), (2, 'b');
create function cd_last(cd_t, cd_t) returns cd_t language sql as $$ select $2 $$;
create aggregate cd_last(cd_t) (sfunc = cd_last, stype = cd_t);
select cd_last(t) from cd_t t;
--> (2,b)
select (cd_last(t order by id desc)).name from cd_t t;
--> a
drop table cd_t;
--> ERROR 2BP01: cannot drop table cd_t because other objects depend on it
create aggregate cd_v(variadic integer[]) (sfunc = array_cat, stype = integer[]);
create function cd_vs(text, variadic integer[]) returns text language sql as $$ select concat($1, '/', array_to_string($2, ',')) $$;
create aggregate cd_v(variadic integer[]) (sfunc = cd_vs, stype = text);
--> ERROR 42723: function "cd_v" already exists with same argument types
select cd_v(id) from cd_t;
--> {1,2}
select cd_v(id, 5, 6) from cd_t;
--> {1,5,6,2,5,6}
select cd_v(variadic array[id, 7]) from cd_t;
--> {1,7,2,7}
create function cd_n(a integer, b integer) returns integer language sql as $$ select a + b $$;
create aggregate cd_n(x integer) (sfunc = cd_n, stype = integer, initcond = '0');
select cd_n(id) from cd_t group by grouping sets ((), (id)) order by 1;
--> 1
--> 2
--> 3
prepare p1 as select cd_n(id) from cd_t where id < $1;
execute p1(2);
--> 1
create table cd_u as select cd_n(id) as s, cd_v(id) as v from cd_t;
select * from cd_u;
--> 3|{1,2}
select pg_typeof(s), pg_typeof(v) from cd_u;
--> integer|integer[]
select cd_n(id) + 1, cd_n(id + 1) * 2, abs(cd_n(-id)) from cd_t;
--> 4|10|3
select name, (select cd_n(u.id) from cd_t u where u.id <= t.id) from cd_t t order by 1;
--> a|1
--> b|3
select cd_n(t.id) from cd_t t left join cd_t u on false;
--> 3
select distinct cd_n(id) over (partition by id % 2) from cd_t order by 1;
--> 1
--> 2
select id, cd_n(id) over (order by id desc rows unbounded preceding) from cd_t order by 1;
--> 1|3
--> 2|2
select cd_n(id) over w, sum(id) over w from cd_t window w as (order by id);
--> 1|1
--> 3|3
create materialized view cd_m as select cd_n(id) as s from cd_t;
select * from cd_m;
--> 3
drop aggregate cd_n(integer);
--> ERROR 2BP01: cannot drop function cd_n(integer) because other objects depend on it
begin;
drop aggregate cd_n(integer) cascade;
--> NOTICE: drop cascades to materialized view cd_m
rollback;
select cd_n(id) from cd_t;
--> 3
drop aggregate cd_n(integer) restrict;
--> ERROR 2BP01: cannot drop function cd_n(integer) because other objects depend on it
drop aggregate cd_n(integer), cd_v(variadic integer[]) cascade;
--> NOTICE: drop cascades to materialized view cd_m
select proname from pg_proc where proname like 'cd\_%' order by 1;
--> cd_last
--> cd_last
--> cd_n
--> cd_vs
create aggregate ce_w(integer) (sfunc = int4pl, stype = integer, finalfunc = int4um, finalfunc_modify = read_write);
select ce_w(x) over (order by x) from generate_series(1, 3) x;
--> ERROR 0A000: aggregate function ce_w(integer) does not support use as a window function
create aggregate ce_v(integer) (sfunc = int4pl, stype = integer, finalfunc = int4um, finalfunc_modify = shareable);
select ce_v(x) over (order by x) from generate_series(1, 3) x;
--> ERROR 0A000: aggregate function ce_v(integer) does not support use as a window function
select '{1,2}'::_int4 as a, pg_typeof('{a}'::_text), pg_typeof('{1.5}'::_numeric);
--> {1,2}|text[]|numeric[]
create table ce_a (a _int8, b _varchar, c "_bool" default '{t}');
insert into ce_a values ('{1}', '{x,y}');
select * from ce_a;
--> {1}|{x,y}|{t}
select 1::_serial;
--> ERROR 42704: type "_serial" does not exist
select 1::_nothing;
--> ERROR 42704: type "_nothing" does not exist
create aggregate ce_l(anyarray) (sfunc = array_larger, stype = anyarray, initcond = '{}');
select ce_l(x) from (values (array[1, 2]), (array[1, 3]), (array[1])) v(x);
--> {1,3}
select array_larger(array[1, 2], array[2]), array_smaller(array['a'], array['b', 'c']), array_larger(null, array[1]);
--> {2}|{a}|NULL
create function ce_nostrict(integer, integer) returns integer language plpgsql as $$ begin raise notice '% %', $1, $2; return coalesce($1, 100) + coalesce($2, 1000); end $$;
create aggregate ce_ns(integer) (sfunc = ce_nostrict, stype = integer);
select ce_ns(x) from (values (1), (null), (3)) v(x);
--> NOTICE: <NULL> 1
--> NOTICE: 101 <NULL>
--> NOTICE: 1101 3
--> 1104
create function ce_null(integer, integer) returns integer language sql strict as $$ select case when $2 = 2 then null else $1 + $2 end $$;
create aggregate ce_n(integer) (sfunc = ce_null, stype = integer, initcond = '0');
select ce_n(x) from (values (1), (2), (3)) v(x);
--> NULL
select ce_n(x) from (values (1), (3)) v(x);
--> 4
create aggregate ce_n1(integer) (sfunc = ce_null, stype = integer);
select ce_n1(x) from (values (1), (2), (3)) v(x);
--> NULL
select ce_n1(x order by x desc) from (values (1), (2), (3)) v(x);
--> NULL
create function ce_err(integer, integer) returns integer language plpgsql as $$ begin raise exception 'no %', $2 using errcode = 'P0002'; end $$;
create aggregate ce_e(integer) (sfunc = ce_err, stype = integer);
select ce_e(x) from (values (1)) v(x);
--> ERROR P0002: no 1
select ce_e(x) from (values (1)) v(x) where false;
--> NULL
create role ce_role;
revoke execute on function ce_null(integer, integer) from public;
revoke execute on function ce_n1(integer) from public;
set role ce_role;
select ce_n(x) from (values (1)) v(x);
--> 1
select ce_n1(x) from (values (1)) v(x);
--> ERROR 42501: permission denied for aggregate ce_n1
create aggregate ce_mine(integer) (sfunc = ce_null, stype = integer);
--> ERROR 42501: permission denied for schema public
drop aggregate ce_n(integer);
--> ERROR 42501: must be owner of aggregate ce_n
reset role;
drop role ce_role;
select has_function_privilege('ce_n(integer)', 'execute');
--> t
begin read only;
select ce_n(x) from (values (1), (3)) v(x);
--> 4
rollback;
create table ce_log (x integer);
create function ce_write(integer, integer) returns integer language plpgsql as $$ begin insert into ce_log values ($2); return $1 + $2; end $$;
create aggregate ce_wr(integer) (sfunc = ce_write, stype = integer, initcond = '0');
select ce_wr(x) from generate_series(1, 3) x;
--> 6
select * from ce_log order by 1;
--> 1
--> 2
--> 3
select ce_n(x) as a, sum(x), ce_n(x + 1) from generate_series(1, 3) x having ce_n(x) is null;
--> NULL|6|NULL
insert into ce_log select ce_n1(x) from generate_series(4, 5) x returning *;
--> 9
update ce_log set x = (select ce_n1(y) from generate_series(4, 5) y) where x = 1 returning *;
--> 9
select x, ce_n1(x) over (partition by x % 2 order by x rows between unbounded preceding and 1 following) from generate_series(3, 7) x order by x;
--> 3|8
--> 4|10
--> 5|15
--> 6|10
--> 7|15
