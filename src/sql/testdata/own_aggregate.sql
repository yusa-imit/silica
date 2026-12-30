create aggregate ca_sum(integer) (sfunc = int4pl, stype = integer, initcond = '0');
create table ca_t (g integer, n integer, s text);
insert into ca_t values (1, 1, 'a'), (1, 2, 'b'), (2, 3, null), (2, null, 'd'), (3, null, null);
select ca_sum(n) from ca_t;
--> 6
select g, ca_sum(n) from ca_t group by g order by g;
--> 1|3
--> 2|3
--> 3|0
select g, ca_sum(distinct n) filter (where n > 1) from ca_t group by g order by g;
--> 1|2
--> 2|3
--> 3|0
select ca_sum(n) from ca_t where false;
--> 0
select g, n, ca_sum(n) over (partition by g order by n) from ca_t order by g, n;
--> 1|1|1
--> 1|2|3
--> 2|3|3
--> 2|NULL|3
--> 3|NULL|0
create function ca_join_step(text, text) returns text language sql as $$ select case when $2 is null then $1 when $1 is null then $2 else $1 || ', ' || $2 end $$;
create aggregate ca_join(text) (sfunc = ca_join_step, stype = text);
select ca_join(s) from ca_t;
--> a, b, d
select ca_join(s order by s desc) from ca_t;
--> d, b, a
select g, ca_join(s) from ca_t group by g having ca_join(s) is not null order by g;
--> 1|a, b
--> 2|d
create aggregate ca_max(integer) (sfunc = int4larger, stype = integer);
select g, ca_max(n) from ca_t group by g order by 1;
--> 1|2
--> 2|3
--> 3|NULL
create aggregate ca_count(*) (sfunc = int8inc, stype = bigint, initcond = 0);
select ca_count(*) from ca_t;
--> 5
select ca_count() from ca_t;
--> ERROR 42809: ca_count(*) must be used to call a parameterless aggregate function
select ca_count(1) from ca_t;
--> ERROR 42883: function ca_count(integer) does not exist
create function ca_avg_step(numeric[], numeric) returns numeric[] language sql strict as $$ select array[$1[1] + 1, $1[2] + $2] $$;
create function ca_avg_final(numeric[]) returns numeric language sql strict as $$ select case when $1[1] = 0 then null else round($1[2] / $1[1], 2) end $$;
create aggregate ca_avg(numeric) (sfunc = ca_avg_step, stype = numeric[], finalfunc = ca_avg_final, initcond = '{0,0}');
select ca_avg(n) from ca_t;
--> 2.00
select g, ca_avg(n) from ca_t group by g order by g;
--> 1|1.50
--> 2|3.00
--> 3|NULL
select ca_sum(ca_sum(n)) from ca_t;
--> ERROR 42803: aggregate function calls cannot be nested
select ca_sum(n) from ca_t group by ca_sum(n);
--> ERROR 42803: aggregate functions are not allowed in GROUP BY
select * from ca_t where ca_sum(n) > 1;
--> ERROR 42803: aggregate functions are not allowed in WHERE
select g + ca_sum(n) from ca_t;
--> ERROR 42803: column "ca_t.g" must appear in the GROUP BY clause or be used in an aggregate function
select ca_sum(s) from ca_t;
--> ERROR 42883: function ca_sum(text) does not exist
select * from ca_sum(3);
--> ERROR 42803: aggregate functions are not allowed in functions in FROM
drop function ca_sum(integer);
--> ERROR 42809: "ca_sum" is an aggregate function
drop aggregate ca_sum(integer);
select ca_sum(n) from ca_t;
--> ERROR 42883: function ca_sum(integer) does not exist
drop function ca_avg_step(numeric[], numeric);
--> ERROR 2BP01: cannot drop function ca_avg_step(numeric[],numeric) because other objects depend on it
drop aggregate ca_avg(numeric);
drop function ca_avg_step(numeric[], numeric);
drop aggregate ca_nothing(integer);
--> ERROR 42883: aggregate ca_nothing(integer) does not exist
drop aggregate ca_count(*);
create aggregate ca_bad(integer) (sfunc = int4pl);
--> ERROR 42P13: aggregate stype must be specified
create aggregate ca_bad(integer) (stype = integer);
--> ERROR 42P13: aggregate sfunc must be specified
create aggregate ca_bad(integer) (sfunc = nothing_here, stype = integer);
--> ERROR 42883: function nothing_here(integer, integer) does not exist
create aggregate ca_bad(integer) (sfunc = int8pl, stype = integer);
--> ERROR 42804: function int8pl(bigint, bigint) requires run-time type coercion
create aggregate ca_bad(text) (sfunc = int4pl, stype = integer);
--> ERROR 42883: function int4pl(integer, text) does not exist
create aggregate ca_bad(text) (sfunc = textcat, stype = text, wrong = 1);
--> WARNING: aggregate attribute "wrong" not recognized
select ca_bad(s) from ca_t;
--> abd
create aggregate cb_list(anycompatible) (sfunc = array_append, stype = anycompatiblearray, initcond = '{}');
select cb_list(x) from (values (1), (2)) v(x);
--> {1,2}
select cb_list(x) from (values ('a'), ('b')) v(x);
--> {a,b}
create function cb_first(anyelement, anyelement) returns anyelement language sql strict immutable as $$ select $1 $$;
create aggregate cb_first(anyelement) (sfunc = cb_first, stype = anyelement);
select cb_first(x order by x desc) from (values (1), (2)) v(x);
--> 2
select cb_first(x order by x desc) from (values ('2024-01-01'::date), ('2024-02-01')) v(x);
--> 2024-02-01
select cb_first(x) from (values (null), (4), (5)) v(x);
--> 4
create function cb_two_step(bigint, integer, integer) returns bigint language plpgsql as $$ begin return coalesce($1, 0) + $2 * $3; end $$;
create aggregate cb_two(integer, integer) (sfunc = cb_two_step, stype = bigint);
select cb_two(a, b) from (values (1, 2), (3, 4)) v(a, b);
--> 14
create function cb_three_step(text, integer, integer, integer) returns text language sql as $$ select concat($1, $2, $3, $4) $$;
create aggregate cb_three(integer, integer, integer) (sfunc = cb_three_step, stype = text, initcond = '>');
select cb_three(a, b, a + b) from (values (1, 2), (3, 4)) v(a, b);
--> >123347
select cb_three(distinct a, b, 1 order by a, b) from (values (1, 2), (3, 4), (1, 2)) v(a, b);
--> >121341
create function cb_final(text, integer, integer, integer) returns text language sql as $$ select $1 || '<' $$;
create aggregate cb_extra(integer, integer, integer) (sfunc = cb_three_step, stype = text, finalfunc = cb_final, finalfunc_extra, initcond = '>');
select cb_extra(a, b, 0) from (values (1, 2), (3, 4)) v(a, b);
--> >120340<
select cb_extra(a, b) from (values (1, 2), (3, 4)) v(a, b);
--> ERROR 42883: function cb_extra(integer, integer) does not exist
create aggregate cb_old (basetype = integer, sfunc = int4pl, stype = integer, initcond = '10');
select cb_old(x) from generate_series(1, 4) x;
--> 20
create aggregate cb_old_any (basetype = 'any', sfunc = int8inc, stype = bigint, initcond = '0');
select cb_old_any(*) from generate_series(1, 4) x;
--> 4
create or replace aggregate cb_old (integer) (sfunc = int4pl, stype = integer, initcond = '100');
select cb_old(x) from generate_series(1, 4) x;
--> 110
create or replace aggregate cb_old (integer) (sfunc = int8pl, stype = bigint, initcond = '100');
--> ERROR 42804: function int8pl(bigint, bigint) requires run-time type coercion
create aggregate cb_old (integer) (sfunc = int4pl, stype = integer);
--> ERROR 42723: function "cb_old" already exists with same argument types
alter aggregate cb_old(integer) rename to cb_new;
select cb_new(x) from generate_series(1, 4) x;
--> 110
create schema cb_s;
alter aggregate cb_new(integer) set schema cb_s;
select cb_new(x) from generate_series(1, 4) x;
--> ERROR 42883: function cb_new(integer) does not exist
select cb_s.cb_new(x) from generate_series(1, 4) x;
--> 110
comment on aggregate cb_s.cb_new(integer) is 'adds';
select obj_description('cb_s.cb_new'::regproc, 'pg_proc');
--> adds
select proname, prokind, pronargs, prosrc, prolang::regclass is not null from pg_proc where proname like 'cb\_%' and prokind = 'a' order by 1;
--> cb_extra|a|3|aggregate_dummy|t
--> cb_first|a|1|aggregate_dummy|t
--> cb_list|a|1|aggregate_dummy|t
--> cb_new|a|1|aggregate_dummy|t
--> cb_old_any|a|0|aggregate_dummy|t
--> cb_three|a|3|aggregate_dummy|t
--> cb_two|a|2|aggregate_dummy|t
select aggfnoid, aggkind, aggnumdirectargs, aggtransfn, aggfinalfn, aggcombinefn, aggfinalextra, aggfinalmodify, aggmfinalmodify, aggsortop, aggtranstype::regtype, aggtransspace, agginitval from pg_aggregate where aggfnoid::text like 'cb\_%' order by aggfnoid::text;
--> cb_extra|n|0|cb_three_step|cb_final|-|t|r|r|0|text|0|>
--> cb_list|n|0|array_append|-|-|f|r|r|0|anycompatiblearray|0|{}
--> cb_old_any|n|0|int8inc|-|-|f|r|r|0|bigint|0|0
--> cb_s.cb_new|n|0|int4pl|-|-|f|r|r|0|integer|0|100
--> cb_three|n|0|cb_three_step|-|-|f|r|r|0|text|0|>
--> cb_two|n|0|cb_two_step|-|-|f|r|r|0|bigint|0|NULL
select pg_get_functiondef('cb_first(anyelement)'::regprocedure);
--> ERROR 42809: "cb_first" is an aggregate function
select pg_get_function_arguments('cb_three(integer, integer, integer)'::regprocedure), pg_get_function_result('cb_two'::regproc);
--> integer, integer, integer|bigint
select routine_name, routine_type, data_type from information_schema.routines where routine_name like 'cb\_%' order by 1, 2;
--> cb_extra|NULL|text
--> cb_final|FUNCTION|text
--> cb_first|FUNCTION|anyelement
--> cb_first|NULL|anyelement
--> cb_list|NULL|anycompatiblearray
--> cb_new|NULL|integer
--> cb_old_any|NULL|bigint
--> cb_three|NULL|text
--> cb_three_step|FUNCTION|text
--> cb_two|NULL|bigint
--> cb_two_step|FUNCTION|bigint
create view cb_v as select cb_two(a, b) as t from (values (1, 2), (3, 4)) v(a, b);
select * from cb_v;
--> 14
drop aggregate cb_two(integer, integer);
--> ERROR 2BP01: cannot drop function cb_two(integer,integer) because other objects depend on it
drop aggregate cb_two(integer, integer) cascade;
--> NOTICE: drop cascades to view cb_v
create aggregate cb_u(text) (sfunc = textcat, stype = text, initcond = 'x', combinefunc = textcat, parallel = safe, sspace = 100);
select cb_u(x), cb_u(x) filter (where x > 'a') from (values ('a'), ('b')) v(x);
--> xab|xb
create aggregate cb_w(text) (sfunc = textcat, stype = text, foo = 1);
--> WARNING: aggregate attribute "foo" not recognized
create aggregate cb_x(text) (sfunc = textcat, stype = text, parallel = wrong);
--> ERROR 42601: parameter "parallel" must be SAFE, RESTRICTED, or UNSAFE
call cb_u('a');
--> ERROR 42809: cb_u(unknown) is not a procedure
select cb_u(x) over () from (values ('a'), ('b')) v(x);
--> xab
--> xab
select x, cb_u(x) over (order by x rows between 1 preceding and current row) from (values ('a'), ('b'), ('c')) v(x);
--> a|xa
--> b|xab
--> c|xbc
select cb_u(x), grouping(x) from (values ('a'), ('b')) v(x) group by rollup (x) order by 1;
--> xa|0
--> xab|1
--> xb|0
explain (costs off) select cb_u(x) from (values ('a'), ('b')) v(x);
--> Aggregate
-->   ->  Values Scan on "*VALUES*"
create table cb_t (a integer default cb_old(1));
--> ERROR 42883: function cb_old(integer) does not exist
create table cb_t (a text check (cb_u(a) > 'a'));
--> ERROR 42803: aggregate functions are not allowed in check constraints
create function cb_calls() returns text language sql as $$ select cb_u(x) from (values ('p'), ('q')) v(x) $$;
select cb_calls();
--> xpq
do $$ declare r text; begin select cb_u(x) into r from (values ('p'), ('q')) v(x); raise notice '%', r; end $$;
--> NOTICE: xpq
drop function cb_three_step(text, integer, integer, integer);
--> ERROR 2BP01: cannot drop function cb_three_step(text,integer,integer,integer) because other objects depend on it
create table cc_t (id integer, v numeric);
insert into cc_t select x, x * 1.5 from generate_series(1, 5) x;
create function cc_acc(s numeric[], numeric) returns numeric[] language plpgsql as $$ begin if $2 is null then return s; end if; s[1] := s[1] + 1; s[2] := s[2] + $2; return s; end $$;
create function cc_fin(numeric[]) returns numeric language sql as $$ select $1[2] / nullif($1[1], 0) $$;
create aggregate cc_mean(numeric) (sfunc = cc_acc, stype = numeric[], finalfunc = cc_fin, initcond = '{0,0}');
select cc_mean(v) from cc_t;
--> 4.5000000000000000
select cc_mean(id) from cc_t;
--> 3.0000000000000000
select id % 2, cc_mean(v) from cc_t group by 1 having cc_mean(v) > 4.4 order by 1;
--> 0|4.5000000000000000
--> 1|4.5000000000000000
select cc_mean(v) filter (where id > 2), sum(v), count(*) from cc_t;
--> 6.0000000000000000|22.5|5
drop function cc_acc(numeric[], numeric);
--> ERROR 2BP01: cannot drop function cc_acc(numeric[],numeric) because other objects depend on it
drop function cc_fin(numeric[]) cascade;
--> NOTICE: drop cascades to function cc_mean(numeric)
select cc_mean(v) from cc_t;
--> ERROR 42883: function cc_mean(numeric) does not exist
create type cc_pair as (a integer, b text);
create function cc_pair_step(cc_pair, integer) returns cc_pair language sql as $$ select row(coalesce(($1).a, 0) + $2, coalesce(($1).b, '') || $2)::cc_pair $$;
create function cc_pair_end(cc_pair) returns text language sql as $$ select ($1).a || ':' || ($1).b $$;
create aggregate cc_pairs(integer) (sfunc = cc_pair_step, stype = cc_pair, finalfunc = cc_pair_end);
select cc_pairs(id) from cc_t;
--> 15:12345
create aggregate cc_pairs2(integer) (sfunc = cc_pair_step, stype = cc_pair);
select cc_pairs2(id) from cc_t;
--> (15,12345)
select (cc_pairs2(id)).a from cc_t;
--> 15
drop type cc_pair;
--> ERROR 2BP01: cannot drop type cc_pair because other objects depend on it
create domain cc_pos as integer check (value > 0);
create function cc_pos_step(cc_pos, integer) returns cc_pos language sql as $$ select ($1 + $2)::cc_pos $$;
create aggregate cc_positive(integer) (sfunc = cc_pos_step, stype = cc_pos, initcond = '1');
select cc_positive(id) from cc_t;
--> 16
select cc_positive(-id) from cc_t;
--> ERROR 23514: value for domain cc_pos violates check constraint "cc_pos_check"
create aggregate cc_bad(integer) (sfunc = cc_pos_step, stype = cc_pos, initcond = '-1');
--> ERROR 23514: value for domain cc_pos violates check constraint "cc_pos_check"
select cc_bad(id) from cc_t;
--> ERROR 42883: function cc_bad(integer) does not exist
create aggregate cc_bad2(integer) (sfunc = int4pl, stype = integer, initcond = 'x');
--> ERROR 22P02: invalid input syntax for type integer: "x"
create aggregate cc_err(integer) (sfunc = int4div, stype = integer, initcond = '1');
select cc_err(id - 1) from cc_t;
--> ERROR 22012: division by zero
create aggregate cc_over(integer) (sfunc = int4mul, stype = integer, initcond = '100000');
select cc_over(id * 100000) from cc_t;
--> ERROR 22003: integer out of range
create aggregate cc_float(double precision) (sfunc = float8_accum, stype = double precision[], finalfunc = float8_avg, initcond = '{0,0,0}');
select cc_float(id), cc_float(v::double precision) from cc_t;
--> 3|4.5
create aggregate cc_bool(boolean) (sfunc = booland_statefunc, stype = boolean, sortop = <);
select cc_bool(id > 0), cc_bool(id > 1) from cc_t;
--> t|f
create aggregate cc_json(jsonb) (sfunc = jsonb_concat, stype = jsonb, initcond = '{}');
select cc_json(jsonb_build_object(id, v)) from cc_t;
--> {"1": 1.5, "2": 3.0, "3": 4.5, "4": 6.0, "5": 7.5}
create aggregate cc_arr(anycompatiblearray) (sfunc = array_cat, stype = anycompatiblearray, initcond = '{}');
select cc_arr(array[id, id * 2]) from cc_t;
--> {1,2,2,4,3,6,4,8,5,10}
create aggregate cc_ts(timestamp) (sfunc = timestamp_larger, stype = timestamp);
select cc_ts('2024-01-01'::timestamp + id * interval '1 day') from cc_t;
--> 2024-01-06 00:00:00
create aggregate cc_avg4(integer) (sfunc = int4_avg_accum, stype = bigint[], finalfunc = int8_avg, initcond = '{0,0}');
select cc_avg4(id) from cc_t;
--> 3.0000000000000000
select cc_avg4(id) over (order by id) from cc_t;
--> 1.00000000000000000000
--> 1.5000000000000000
--> 2.0000000000000000
--> 2.5000000000000000
--> 3.0000000000000000
create aggregate cc_sum4(integer) (sfunc = int4_sum, stype = bigint);
select cc_sum4(id), cc_sum4(null) from cc_t;
--> 15|NULL
create aggregate cc_none (sfunc = int4pl, stype = integer);
--> ERROR 42P13: aggregate input type must be specified
create aggregate cc_two2(integer) (sfunc1 = int4pl, stype1 = integer, initcond1 = '5');
select cc_two2(id) from cc_t;
--> 20
create aggregate cc_ff(integer) (sfunc = int4pl, stype = integer, finalfunc = nothing_here);
--> ERROR 42883: function nothing_here(integer) does not exist
create aggregate cc_ff(integer) (sfunc = int4pl, stype = integer, finalfunc = int4larger);
--> ERROR 42883: function int4larger(integer) does not exist
create aggregate cc_ff(integer) (sfunc = int4pl, stype = integer, finalfunc_modify = read_write, finalfunc = int4um);
select cc_ff(id) from cc_t;
--> -15
create aggregate sum(integer) (sfunc = int4pl, stype = integer);
create function cc_ff(integer) returns integer language sql as $$ select 1 $$;
--> ERROR 42723: function "cc_ff" already exists with same argument types
create or replace function cc_ff(integer) returns integer language sql as $$ select 1 $$;
--> ERROR 42809: cannot change routine kind
create aggregate cc_fin2(integer) (sfunc = int4pl, stype = integer);
drop function cc_fin2;
--> ERROR 42809: "cc_fin2" is an aggregate function
alter function cc_ff(integer) strict;
--> ERROR 42809: "cc_ff" is an aggregate function
alter function cc_ff(integer) rename to cc_gg;
grant execute on function cc_gg(integer) to public;
select cc_gg(id) from cc_t limit 0;
create index on cc_t (cc_gg(id));
--> ERROR 42803: aggregate functions are not allowed in index expressions
select id from cc_t order by cc_gg(id);
--> ERROR 42803: column "cc_t.id" must appear in the GROUP BY clause or be used in an aggregate function
update cc_t set id = cc_gg(id);
--> ERROR 42803: aggregate functions are not allowed in UPDATE
insert into cc_t values (cc_gg(1), 2);
--> ERROR 42803: aggregate functions are not allowed in VALUES
select (select cc_gg(id) from cc_t);
--> -15
select t.v from cc_t t where t.id = (select cc_gg(id) / 3 from cc_t);
select cc_gg(id) within group (order by id) from cc_t;
--> ERROR 42883: function cc_gg(integer, integer) does not exist
select cc_gg(distinct id) over () from cc_t;
--> ERROR 0A000: DISTINCT is not implemented for window functions
select cc_gg(id order by id) over () from cc_t;
--> ERROR 0A000: aggregate ORDER BY is not implemented for window functions
select row_number() over (order by cc_gg(id)) from cc_t group by v order by 1;
--> 1
--> 2
--> 3
--> 4
--> 5
