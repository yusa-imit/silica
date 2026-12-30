set timezone = 'UTC';
select int2pl(7::smallint, (-3)::smallint) as v, pg_typeof(int2pl(7::smallint, (-3)::smallint)) as t;
--> 4|smallint
select int2mi(7::smallint, (-3)::smallint) as v, pg_typeof(int2mi(7::smallint, (-3)::smallint)) as t;
--> 10|smallint
select int2mul(7::smallint, (-3)::smallint) as v, pg_typeof(int2mul(7::smallint, (-3)::smallint)) as t;
--> -21|smallint
select int2div(7::smallint, (-3)::smallint) as v, pg_typeof(int2div(7::smallint, (-3)::smallint)) as t;
--> -2|smallint
select int2mod(7::smallint, (-3)::smallint) as v, pg_typeof(int2mod(7::smallint, (-3)::smallint)) as t;
--> 1|smallint
select int2and(7::smallint, (-3)::smallint) as v, pg_typeof(int2and(7::smallint, (-3)::smallint)) as t;
--> 5|smallint
select int2or(7::smallint, (-3)::smallint) as v, pg_typeof(int2or(7::smallint, (-3)::smallint)) as t;
--> -1|smallint
select int2xor(7::smallint, (-3)::smallint) as v, pg_typeof(int2xor(7::smallint, (-3)::smallint)) as t;
--> -6|smallint
select int2larger(7::smallint, (-3)::smallint) as v, pg_typeof(int2larger(7::smallint, (-3)::smallint)) as t;
--> 7|smallint
select int2smaller(7::smallint, (-3)::smallint) as v, pg_typeof(int2smaller(7::smallint, (-3)::smallint)) as t;
--> -3|smallint
select int2eq(7::smallint, (-3)::smallint) as v, pg_typeof(int2eq(7::smallint, (-3)::smallint)) as t;
--> f|boolean
select int2ne(7::smallint, (-3)::smallint) as v, pg_typeof(int2ne(7::smallint, (-3)::smallint)) as t;
--> t|boolean
select int2lt(7::smallint, (-3)::smallint) as v, pg_typeof(int2lt(7::smallint, (-3)::smallint)) as t;
--> f|boolean
select int2le(7::smallint, (-3)::smallint) as v, pg_typeof(int2le(7::smallint, (-3)::smallint)) as t;
--> f|boolean
select int2gt(7::smallint, (-3)::smallint) as v, pg_typeof(int2gt(7::smallint, (-3)::smallint)) as t;
--> t|boolean
select int2ge(7::smallint, (-3)::smallint) as v, pg_typeof(int2ge(7::smallint, (-3)::smallint)) as t;
--> t|boolean
select int2um(7::smallint) as v, pg_typeof(int2um(7::smallint)) as t;
--> -7|smallint
select int24pl(7::smallint, -3) as v, pg_typeof(int24pl(7::smallint, -3)) as t;
--> 4|integer
select int24mi(7::smallint, -3) as v, pg_typeof(int24mi(7::smallint, -3)) as t;
--> 10|integer
select int24mul(7::smallint, -3) as v, pg_typeof(int24mul(7::smallint, -3)) as t;
--> -21|integer
select int24div(7::smallint, -3) as v, pg_typeof(int24div(7::smallint, -3)) as t;
--> -2|integer
select int24eq(7::smallint, -3) as v, pg_typeof(int24eq(7::smallint, -3)) as t;
--> f|boolean
select int24ne(7::smallint, -3) as v, pg_typeof(int24ne(7::smallint, -3)) as t;
--> t|boolean
select int24lt(7::smallint, -3) as v, pg_typeof(int24lt(7::smallint, -3)) as t;
--> f|boolean
select int24le(7::smallint, -3) as v, pg_typeof(int24le(7::smallint, -3)) as t;
--> f|boolean
select int24gt(7::smallint, -3) as v, pg_typeof(int24gt(7::smallint, -3)) as t;
--> t|boolean
select int24ge(7::smallint, -3) as v, pg_typeof(int24ge(7::smallint, -3)) as t;
--> t|boolean
select int28pl(7::smallint, (-3)::bigint) as v, pg_typeof(int28pl(7::smallint, (-3)::bigint)) as t;
--> 4|bigint
select int28mi(7::smallint, (-3)::bigint) as v, pg_typeof(int28mi(7::smallint, (-3)::bigint)) as t;
--> 10|bigint
select int28mul(7::smallint, (-3)::bigint) as v, pg_typeof(int28mul(7::smallint, (-3)::bigint)) as t;
--> -21|bigint
select int28div(7::smallint, (-3)::bigint) as v, pg_typeof(int28div(7::smallint, (-3)::bigint)) as t;
--> -2|bigint
select int28eq(7::smallint, (-3)::bigint) as v, pg_typeof(int28eq(7::smallint, (-3)::bigint)) as t;
--> f|boolean
select int28ne(7::smallint, (-3)::bigint) as v, pg_typeof(int28ne(7::smallint, (-3)::bigint)) as t;
--> t|boolean
select int28lt(7::smallint, (-3)::bigint) as v, pg_typeof(int28lt(7::smallint, (-3)::bigint)) as t;
--> f|boolean
select int28le(7::smallint, (-3)::bigint) as v, pg_typeof(int28le(7::smallint, (-3)::bigint)) as t;
--> f|boolean
select int28gt(7::smallint, (-3)::bigint) as v, pg_typeof(int28gt(7::smallint, (-3)::bigint)) as t;
--> t|boolean
select int28ge(7::smallint, (-3)::bigint) as v, pg_typeof(int28ge(7::smallint, (-3)::bigint)) as t;
--> t|boolean
select int4pl(7, -3) as v, pg_typeof(int4pl(7, -3)) as t;
--> 4|integer
select int4mi(7, -3) as v, pg_typeof(int4mi(7, -3)) as t;
--> 10|integer
select int4mul(7, -3) as v, pg_typeof(int4mul(7, -3)) as t;
--> -21|integer
select int4div(7, -3) as v, pg_typeof(int4div(7, -3)) as t;
--> -2|integer
select int4mod(7, -3) as v, pg_typeof(int4mod(7, -3)) as t;
--> 1|integer
select int4and(7, -3) as v, pg_typeof(int4and(7, -3)) as t;
--> 5|integer
select int4or(7, -3) as v, pg_typeof(int4or(7, -3)) as t;
--> -1|integer
select int4xor(7, -3) as v, pg_typeof(int4xor(7, -3)) as t;
--> -6|integer
select int4larger(7, -3) as v, pg_typeof(int4larger(7, -3)) as t;
--> 7|integer
select int4smaller(7, -3) as v, pg_typeof(int4smaller(7, -3)) as t;
--> -3|integer
select int4eq(7, -3) as v, pg_typeof(int4eq(7, -3)) as t;
--> f|boolean
select int4ne(7, -3) as v, pg_typeof(int4ne(7, -3)) as t;
--> t|boolean
select int4lt(7, -3) as v, pg_typeof(int4lt(7, -3)) as t;
--> f|boolean
select int4le(7, -3) as v, pg_typeof(int4le(7, -3)) as t;
--> f|boolean
select int4gt(7, -3) as v, pg_typeof(int4gt(7, -3)) as t;
--> t|boolean
select int4ge(7, -3) as v, pg_typeof(int4ge(7, -3)) as t;
--> t|boolean
select int4um(7) as v, pg_typeof(int4um(7)) as t;
--> -7|integer
select int42pl(7, (-3)::smallint) as v, pg_typeof(int42pl(7, (-3)::smallint)) as t;
--> 4|integer
select int42mi(7, (-3)::smallint) as v, pg_typeof(int42mi(7, (-3)::smallint)) as t;
--> 10|integer
select int42mul(7, (-3)::smallint) as v, pg_typeof(int42mul(7, (-3)::smallint)) as t;
--> -21|integer
select int42div(7, (-3)::smallint) as v, pg_typeof(int42div(7, (-3)::smallint)) as t;
--> -2|integer
select int42eq(7, (-3)::smallint) as v, pg_typeof(int42eq(7, (-3)::smallint)) as t;
--> f|boolean
select int42ne(7, (-3)::smallint) as v, pg_typeof(int42ne(7, (-3)::smallint)) as t;
--> t|boolean
select int42lt(7, (-3)::smallint) as v, pg_typeof(int42lt(7, (-3)::smallint)) as t;
--> f|boolean
select int42le(7, (-3)::smallint) as v, pg_typeof(int42le(7, (-3)::smallint)) as t;
--> f|boolean
select int42gt(7, (-3)::smallint) as v, pg_typeof(int42gt(7, (-3)::smallint)) as t;
--> t|boolean
select int42ge(7, (-3)::smallint) as v, pg_typeof(int42ge(7, (-3)::smallint)) as t;
--> t|boolean
select int48pl(7, (-3)::bigint) as v, pg_typeof(int48pl(7, (-3)::bigint)) as t;
--> 4|bigint
select int48mi(7, (-3)::bigint) as v, pg_typeof(int48mi(7, (-3)::bigint)) as t;
--> 10|bigint
select int48mul(7, (-3)::bigint) as v, pg_typeof(int48mul(7, (-3)::bigint)) as t;
--> -21|bigint
select int48div(7, (-3)::bigint) as v, pg_typeof(int48div(7, (-3)::bigint)) as t;
--> -2|bigint
select int48eq(7, (-3)::bigint) as v, pg_typeof(int48eq(7, (-3)::bigint)) as t;
--> f|boolean
select int48ne(7, (-3)::bigint) as v, pg_typeof(int48ne(7, (-3)::bigint)) as t;
--> t|boolean
select int48lt(7, (-3)::bigint) as v, pg_typeof(int48lt(7, (-3)::bigint)) as t;
--> f|boolean
select int48le(7, (-3)::bigint) as v, pg_typeof(int48le(7, (-3)::bigint)) as t;
--> f|boolean
select int48gt(7, (-3)::bigint) as v, pg_typeof(int48gt(7, (-3)::bigint)) as t;
--> t|boolean
select int48ge(7, (-3)::bigint) as v, pg_typeof(int48ge(7, (-3)::bigint)) as t;
--> t|boolean
select int8pl(7::bigint, (-3)::bigint) as v, pg_typeof(int8pl(7::bigint, (-3)::bigint)) as t;
--> 4|bigint
select int8mi(7::bigint, (-3)::bigint) as v, pg_typeof(int8mi(7::bigint, (-3)::bigint)) as t;
--> 10|bigint
select int8mul(7::bigint, (-3)::bigint) as v, pg_typeof(int8mul(7::bigint, (-3)::bigint)) as t;
--> -21|bigint
select int8div(7::bigint, (-3)::bigint) as v, pg_typeof(int8div(7::bigint, (-3)::bigint)) as t;
--> -2|bigint
select int8mod(7::bigint, (-3)::bigint) as v, pg_typeof(int8mod(7::bigint, (-3)::bigint)) as t;
--> 1|bigint
select int8and(7::bigint, (-3)::bigint) as v, pg_typeof(int8and(7::bigint, (-3)::bigint)) as t;
--> 5|bigint
select int8or(7::bigint, (-3)::bigint) as v, pg_typeof(int8or(7::bigint, (-3)::bigint)) as t;
--> -1|bigint
select int8xor(7::bigint, (-3)::bigint) as v, pg_typeof(int8xor(7::bigint, (-3)::bigint)) as t;
--> -6|bigint
select int8larger(7::bigint, (-3)::bigint) as v, pg_typeof(int8larger(7::bigint, (-3)::bigint)) as t;
--> 7|bigint
select int8smaller(7::bigint, (-3)::bigint) as v, pg_typeof(int8smaller(7::bigint, (-3)::bigint)) as t;
--> -3|bigint
select int8eq(7::bigint, (-3)::bigint) as v, pg_typeof(int8eq(7::bigint, (-3)::bigint)) as t;
--> f|boolean
select int8ne(7::bigint, (-3)::bigint) as v, pg_typeof(int8ne(7::bigint, (-3)::bigint)) as t;
--> t|boolean
select int8lt(7::bigint, (-3)::bigint) as v, pg_typeof(int8lt(7::bigint, (-3)::bigint)) as t;
--> f|boolean
select int8le(7::bigint, (-3)::bigint) as v, pg_typeof(int8le(7::bigint, (-3)::bigint)) as t;
--> f|boolean
select int8gt(7::bigint, (-3)::bigint) as v, pg_typeof(int8gt(7::bigint, (-3)::bigint)) as t;
--> t|boolean
select int8ge(7::bigint, (-3)::bigint) as v, pg_typeof(int8ge(7::bigint, (-3)::bigint)) as t;
--> t|boolean
select int8um(7::bigint) as v, pg_typeof(int8um(7::bigint)) as t;
--> -7|bigint
select int82pl(7::bigint, (-3)::smallint) as v, pg_typeof(int82pl(7::bigint, (-3)::smallint)) as t;
--> 4|bigint
select int82mi(7::bigint, (-3)::smallint) as v, pg_typeof(int82mi(7::bigint, (-3)::smallint)) as t;
--> 10|bigint
select int82mul(7::bigint, (-3)::smallint) as v, pg_typeof(int82mul(7::bigint, (-3)::smallint)) as t;
--> -21|bigint
select int82div(7::bigint, (-3)::smallint) as v, pg_typeof(int82div(7::bigint, (-3)::smallint)) as t;
--> -2|bigint
select int82eq(7::bigint, (-3)::smallint) as v, pg_typeof(int82eq(7::bigint, (-3)::smallint)) as t;
--> f|boolean
select int82ne(7::bigint, (-3)::smallint) as v, pg_typeof(int82ne(7::bigint, (-3)::smallint)) as t;
--> t|boolean
select int82lt(7::bigint, (-3)::smallint) as v, pg_typeof(int82lt(7::bigint, (-3)::smallint)) as t;
--> f|boolean
select int82le(7::bigint, (-3)::smallint) as v, pg_typeof(int82le(7::bigint, (-3)::smallint)) as t;
--> f|boolean
select int82gt(7::bigint, (-3)::smallint) as v, pg_typeof(int82gt(7::bigint, (-3)::smallint)) as t;
--> t|boolean
select int82ge(7::bigint, (-3)::smallint) as v, pg_typeof(int82ge(7::bigint, (-3)::smallint)) as t;
--> t|boolean
select int84pl(7::bigint, -3) as v, pg_typeof(int84pl(7::bigint, -3)) as t;
--> 4|bigint
select int84mi(7::bigint, -3) as v, pg_typeof(int84mi(7::bigint, -3)) as t;
--> 10|bigint
select int84mul(7::bigint, -3) as v, pg_typeof(int84mul(7::bigint, -3)) as t;
--> -21|bigint
select int84div(7::bigint, -3) as v, pg_typeof(int84div(7::bigint, -3)) as t;
--> -2|bigint
select int84eq(7::bigint, -3) as v, pg_typeof(int84eq(7::bigint, -3)) as t;
--> f|boolean
select int84ne(7::bigint, -3) as v, pg_typeof(int84ne(7::bigint, -3)) as t;
--> t|boolean
select int84lt(7::bigint, -3) as v, pg_typeof(int84lt(7::bigint, -3)) as t;
--> f|boolean
select int84le(7::bigint, -3) as v, pg_typeof(int84le(7::bigint, -3)) as t;
--> f|boolean
select int84gt(7::bigint, -3) as v, pg_typeof(int84gt(7::bigint, -3)) as t;
--> t|boolean
select int84ge(7::bigint, -3) as v, pg_typeof(int84ge(7::bigint, -3)) as t;
--> t|boolean
select float4pl(1.5::real, (-2.25)::real) as v, pg_typeof(float4pl(1.5::real, (-2.25)::real)) as t;
--> -0.75|real
select float4mi(1.5::real, (-2.25)::real) as v, pg_typeof(float4mi(1.5::real, (-2.25)::real)) as t;
--> 3.75|real
select float4mul(1.5::real, (-2.25)::real) as v, pg_typeof(float4mul(1.5::real, (-2.25)::real)) as t;
--> -3.375|real
select float4larger(1.5::real, (-2.25)::real) as v, pg_typeof(float4larger(1.5::real, (-2.25)::real)) as t;
--> 1.5|real
select float4smaller(1.5::real, (-2.25)::real) as v, pg_typeof(float4smaller(1.5::real, (-2.25)::real)) as t;
--> -2.25|real
select float4eq(1.5::real, (-2.25)::real) as v, pg_typeof(float4eq(1.5::real, (-2.25)::real)) as t;
--> f|boolean
select float4ne(1.5::real, (-2.25)::real) as v, pg_typeof(float4ne(1.5::real, (-2.25)::real)) as t;
--> t|boolean
select float4lt(1.5::real, (-2.25)::real) as v, pg_typeof(float4lt(1.5::real, (-2.25)::real)) as t;
--> f|boolean
select float4le(1.5::real, (-2.25)::real) as v, pg_typeof(float4le(1.5::real, (-2.25)::real)) as t;
--> f|boolean
select float4gt(1.5::real, (-2.25)::real) as v, pg_typeof(float4gt(1.5::real, (-2.25)::real)) as t;
--> t|boolean
select float4ge(1.5::real, (-2.25)::real) as v, pg_typeof(float4ge(1.5::real, (-2.25)::real)) as t;
--> t|boolean
select float4um(1.5::real) as v, pg_typeof(float4um(1.5::real)) as t;
--> -1.5|real
select float8pl(1.5::float8, (-2.25)::float8) as v, pg_typeof(float8pl(1.5::float8, (-2.25)::float8)) as t;
--> -0.75|double precision
select float8mi(1.5::float8, (-2.25)::float8) as v, pg_typeof(float8mi(1.5::float8, (-2.25)::float8)) as t;
--> 3.75|double precision
select float8mul(1.5::float8, (-2.25)::float8) as v, pg_typeof(float8mul(1.5::float8, (-2.25)::float8)) as t;
--> -3.375|double precision
select float8div(1.5::float8, (-2.25)::float8) as v, pg_typeof(float8div(1.5::float8, (-2.25)::float8)) as t;
--> -0.6666666666666666|double precision
select float8larger(1.5::float8, (-2.25)::float8) as v, pg_typeof(float8larger(1.5::float8, (-2.25)::float8)) as t;
--> 1.5|double precision
select float8smaller(1.5::float8, (-2.25)::float8) as v, pg_typeof(float8smaller(1.5::float8, (-2.25)::float8)) as t;
--> -2.25|double precision
select float8eq(1.5::float8, (-2.25)::float8) as v, pg_typeof(float8eq(1.5::float8, (-2.25)::float8)) as t;
--> f|boolean
select float8ne(1.5::float8, (-2.25)::float8) as v, pg_typeof(float8ne(1.5::float8, (-2.25)::float8)) as t;
--> t|boolean
select float8lt(1.5::float8, (-2.25)::float8) as v, pg_typeof(float8lt(1.5::float8, (-2.25)::float8)) as t;
--> f|boolean
select float8le(1.5::float8, (-2.25)::float8) as v, pg_typeof(float8le(1.5::float8, (-2.25)::float8)) as t;
--> f|boolean
select float8gt(1.5::float8, (-2.25)::float8) as v, pg_typeof(float8gt(1.5::float8, (-2.25)::float8)) as t;
--> t|boolean
select float8ge(1.5::float8, (-2.25)::float8) as v, pg_typeof(float8ge(1.5::float8, (-2.25)::float8)) as t;
--> t|boolean
select float8um(1.5::float8) as v, pg_typeof(float8um(1.5::float8)) as t;
--> -1.5|double precision
select booleq(true, false) as v, pg_typeof(booleq(true, false)) as t;
--> f|boolean
select boolne(true, false) as v, pg_typeof(boolne(true, false)) as t;
--> t|boolean
select boollt(true, false) as v, pg_typeof(boollt(true, false)) as t;
--> f|boolean
select boolle(true, false) as v, pg_typeof(boolle(true, false)) as t;
--> f|boolean
select boolgt(true, false) as v, pg_typeof(boolgt(true, false)) as t;
--> t|boolean
select boolge(true, false) as v, pg_typeof(boolge(true, false)) as t;
--> t|boolean
select byteaeq('a'::bytea, 'b'::bytea) as v, pg_typeof(byteaeq('a'::bytea, 'b'::bytea)) as t;
--> f|boolean
select byteane('a'::bytea, 'b'::bytea) as v, pg_typeof(byteane('a'::bytea, 'b'::bytea)) as t;
--> t|boolean
select bytealt('a'::bytea, 'b'::bytea) as v, pg_typeof(bytealt('a'::bytea, 'b'::bytea)) as t;
--> t|boolean
select byteale('a'::bytea, 'b'::bytea) as v, pg_typeof(byteale('a'::bytea, 'b'::bytea)) as t;
--> t|boolean
select byteagt('a'::bytea, 'b'::bytea) as v, pg_typeof(byteagt('a'::bytea, 'b'::bytea)) as t;
--> f|boolean
select byteage('a'::bytea, 'b'::bytea) as v, pg_typeof(byteage('a'::bytea, 'b'::bytea)) as t;
--> f|boolean
select date_eq('2024-01-01'::date, '2024-02-01'::date) as v, pg_typeof(date_eq('2024-01-01'::date, '2024-02-01'::date)) as t;
--> f|boolean
select date_ne('2024-01-01'::date, '2024-02-01'::date) as v, pg_typeof(date_ne('2024-01-01'::date, '2024-02-01'::date)) as t;
--> t|boolean
select date_lt('2024-01-01'::date, '2024-02-01'::date) as v, pg_typeof(date_lt('2024-01-01'::date, '2024-02-01'::date)) as t;
--> t|boolean
select date_le('2024-01-01'::date, '2024-02-01'::date) as v, pg_typeof(date_le('2024-01-01'::date, '2024-02-01'::date)) as t;
--> t|boolean
select date_gt('2024-01-01'::date, '2024-02-01'::date) as v, pg_typeof(date_gt('2024-01-01'::date, '2024-02-01'::date)) as t;
--> f|boolean
select date_ge('2024-01-01'::date, '2024-02-01'::date) as v, pg_typeof(date_ge('2024-01-01'::date, '2024-02-01'::date)) as t;
--> f|boolean
select interval_eq('1 day'::interval, '30 hours'::interval) as v, pg_typeof(interval_eq('1 day'::interval, '30 hours'::interval)) as t;
--> f|boolean
select interval_ne('1 day'::interval, '30 hours'::interval) as v, pg_typeof(interval_ne('1 day'::interval, '30 hours'::interval)) as t;
--> t|boolean
select interval_lt('1 day'::interval, '30 hours'::interval) as v, pg_typeof(interval_lt('1 day'::interval, '30 hours'::interval)) as t;
--> t|boolean
select interval_le('1 day'::interval, '30 hours'::interval) as v, pg_typeof(interval_le('1 day'::interval, '30 hours'::interval)) as t;
--> t|boolean
select interval_gt('1 day'::interval, '30 hours'::interval) as v, pg_typeof(interval_gt('1 day'::interval, '30 hours'::interval)) as t;
--> f|boolean
select interval_ge('1 day'::interval, '30 hours'::interval) as v, pg_typeof(interval_ge('1 day'::interval, '30 hours'::interval)) as t;
--> f|boolean
select jsonb_eq('[1]'::jsonb, '{"a": 1}'::jsonb) as v, pg_typeof(jsonb_eq('[1]'::jsonb, '{"a": 1}'::jsonb)) as t;
--> f|boolean
select jsonb_ne('[1]'::jsonb, '{"a": 1}'::jsonb) as v, pg_typeof(jsonb_ne('[1]'::jsonb, '{"a": 1}'::jsonb)) as t;
--> t|boolean
select jsonb_lt('[1]'::jsonb, '{"a": 1}'::jsonb) as v, pg_typeof(jsonb_lt('[1]'::jsonb, '{"a": 1}'::jsonb)) as t;
--> t|boolean
select jsonb_le('[1]'::jsonb, '{"a": 1}'::jsonb) as v, pg_typeof(jsonb_le('[1]'::jsonb, '{"a": 1}'::jsonb)) as t;
--> t|boolean
select jsonb_gt('[1]'::jsonb, '{"a": 1}'::jsonb) as v, pg_typeof(jsonb_gt('[1]'::jsonb, '{"a": 1}'::jsonb)) as t;
--> f|boolean
select jsonb_ge('[1]'::jsonb, '{"a": 1}'::jsonb) as v, pg_typeof(jsonb_ge('[1]'::jsonb, '{"a": 1}'::jsonb)) as t;
--> f|boolean
select network_eq('10.0.0.1'::inet, '10.0.0.0/8'::inet) as v, pg_typeof(network_eq('10.0.0.1'::inet, '10.0.0.0/8'::inet)) as t;
--> f|boolean
select network_ne('10.0.0.1'::inet, '10.0.0.0/8'::inet) as v, pg_typeof(network_ne('10.0.0.1'::inet, '10.0.0.0/8'::inet)) as t;
--> t|boolean
select network_lt('10.0.0.1'::inet, '10.0.0.0/8'::inet) as v, pg_typeof(network_lt('10.0.0.1'::inet, '10.0.0.0/8'::inet)) as t;
--> f|boolean
select network_le('10.0.0.1'::inet, '10.0.0.0/8'::inet) as v, pg_typeof(network_le('10.0.0.1'::inet, '10.0.0.0/8'::inet)) as t;
--> f|boolean
select network_gt('10.0.0.1'::inet, '10.0.0.0/8'::inet) as v, pg_typeof(network_gt('10.0.0.1'::inet, '10.0.0.0/8'::inet)) as t;
--> t|boolean
select network_ge('10.0.0.1'::inet, '10.0.0.0/8'::inet) as v, pg_typeof(network_ge('10.0.0.1'::inet, '10.0.0.0/8'::inet)) as t;
--> t|boolean
select numeric_eq(1.50, 1.5) as v, pg_typeof(numeric_eq(1.50, 1.5)) as t;
--> t|boolean
select numeric_ne(1.50, 1.5) as v, pg_typeof(numeric_ne(1.50, 1.5)) as t;
--> f|boolean
select numeric_lt(1.50, 1.5) as v, pg_typeof(numeric_lt(1.50, 1.5)) as t;
--> f|boolean
select numeric_le(1.50, 1.5) as v, pg_typeof(numeric_le(1.50, 1.5)) as t;
--> t|boolean
select numeric_gt(1.50, 1.5) as v, pg_typeof(numeric_gt(1.50, 1.5)) as t;
--> f|boolean
select numeric_ge(1.50, 1.5) as v, pg_typeof(numeric_ge(1.50, 1.5)) as t;
--> t|boolean
select texteq('a'::text, 'B'::text) as v, pg_typeof(texteq('a'::text, 'B'::text)) as t;
--> f|boolean
select textne('a'::text, 'B'::text) as v, pg_typeof(textne('a'::text, 'B'::text)) as t;
--> t|boolean
select text_lt('a'::text, 'B'::text) as v, pg_typeof(text_lt('a'::text, 'B'::text)) as t;
--> f|boolean
select text_le('a'::text, 'B'::text) as v, pg_typeof(text_le('a'::text, 'B'::text)) as t;
--> f|boolean
select text_gt('a'::text, 'B'::text) as v, pg_typeof(text_gt('a'::text, 'B'::text)) as t;
--> t|boolean
select text_ge('a'::text, 'B'::text) as v, pg_typeof(text_ge('a'::text, 'B'::text)) as t;
--> t|boolean
select time_eq('10:00'::time, '11:00'::time) as v, pg_typeof(time_eq('10:00'::time, '11:00'::time)) as t;
--> f|boolean
select time_ne('10:00'::time, '11:00'::time) as v, pg_typeof(time_ne('10:00'::time, '11:00'::time)) as t;
--> t|boolean
select time_lt('10:00'::time, '11:00'::time) as v, pg_typeof(time_lt('10:00'::time, '11:00'::time)) as t;
--> t|boolean
select time_le('10:00'::time, '11:00'::time) as v, pg_typeof(time_le('10:00'::time, '11:00'::time)) as t;
--> t|boolean
select time_gt('10:00'::time, '11:00'::time) as v, pg_typeof(time_gt('10:00'::time, '11:00'::time)) as t;
--> f|boolean
select time_ge('10:00'::time, '11:00'::time) as v, pg_typeof(time_ge('10:00'::time, '11:00'::time)) as t;
--> f|boolean
select timestamp_eq('2024-01-01'::timestamp, '2024-02-01'::timestamp) as v, pg_typeof(timestamp_eq('2024-01-01'::timestamp, '2024-02-01'::timestamp)) as t;
--> f|boolean
select timestamp_ne('2024-01-01'::timestamp, '2024-02-01'::timestamp) as v, pg_typeof(timestamp_ne('2024-01-01'::timestamp, '2024-02-01'::timestamp)) as t;
--> t|boolean
select timestamp_lt('2024-01-01'::timestamp, '2024-02-01'::timestamp) as v, pg_typeof(timestamp_lt('2024-01-01'::timestamp, '2024-02-01'::timestamp)) as t;
--> t|boolean
select timestamp_le('2024-01-01'::timestamp, '2024-02-01'::timestamp) as v, pg_typeof(timestamp_le('2024-01-01'::timestamp, '2024-02-01'::timestamp)) as t;
--> t|boolean
select timestamp_gt('2024-01-01'::timestamp, '2024-02-01'::timestamp) as v, pg_typeof(timestamp_gt('2024-01-01'::timestamp, '2024-02-01'::timestamp)) as t;
--> f|boolean
select timestamp_ge('2024-01-01'::timestamp, '2024-02-01'::timestamp) as v, pg_typeof(timestamp_ge('2024-01-01'::timestamp, '2024-02-01'::timestamp)) as t;
--> f|boolean
select timestamptz_eq('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz) as v, pg_typeof(timestamptz_eq('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz)) as t;
--> f|boolean
select timestamptz_ne('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz) as v, pg_typeof(timestamptz_ne('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz)) as t;
--> t|boolean
select timestamptz_lt('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz) as v, pg_typeof(timestamptz_lt('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz)) as t;
--> t|boolean
select timestamptz_le('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz) as v, pg_typeof(timestamptz_le('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz)) as t;
--> t|boolean
select timestamptz_gt('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz) as v, pg_typeof(timestamptz_gt('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz)) as t;
--> f|boolean
select timestamptz_ge('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz) as v, pg_typeof(timestamptz_ge('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz)) as t;
--> f|boolean
select uuid_eq('00000000-0000-0000-0000-000000000001'::uuid, '00000000-0000-0000-0000-000000000002'::uuid) as v, pg_typeof(uuid_eq('00000000-0000-0000-0000-000000000001'::uuid, '00000000-0000-0000-0000-000000000002'::uuid)) as t;
--> f|boolean
select uuid_ne('00000000-0000-0000-0000-000000000001'::uuid, '00000000-0000-0000-0000-000000000002'::uuid) as v, pg_typeof(uuid_ne('00000000-0000-0000-0000-000000000001'::uuid, '00000000-0000-0000-0000-000000000002'::uuid)) as t;
--> t|boolean
select uuid_lt('00000000-0000-0000-0000-000000000001'::uuid, '00000000-0000-0000-0000-000000000002'::uuid) as v, pg_typeof(uuid_lt('00000000-0000-0000-0000-000000000001'::uuid, '00000000-0000-0000-0000-000000000002'::uuid)) as t;
--> t|boolean
select uuid_le('00000000-0000-0000-0000-000000000001'::uuid, '00000000-0000-0000-0000-000000000002'::uuid) as v, pg_typeof(uuid_le('00000000-0000-0000-0000-000000000001'::uuid, '00000000-0000-0000-0000-000000000002'::uuid)) as t;
--> t|boolean
select uuid_gt('00000000-0000-0000-0000-000000000001'::uuid, '00000000-0000-0000-0000-000000000002'::uuid) as v, pg_typeof(uuid_gt('00000000-0000-0000-0000-000000000001'::uuid, '00000000-0000-0000-0000-000000000002'::uuid)) as t;
--> f|boolean
select uuid_ge('00000000-0000-0000-0000-000000000001'::uuid, '00000000-0000-0000-0000-000000000002'::uuid) as v, pg_typeof(uuid_ge('00000000-0000-0000-0000-000000000001'::uuid, '00000000-0000-0000-0000-000000000002'::uuid)) as t;
--> f|boolean
select boolor_statefunc(true, false) as v, pg_typeof(boolor_statefunc(true, false)) as t;
--> t|boolean
select booland_statefunc(true, false) as v, pg_typeof(booland_statefunc(true, false)) as t;
--> f|boolean
select byteacat('a'::bytea, 'b'::bytea) as v, pg_typeof(byteacat('a'::bytea, 'b'::bytea)) as t;
--> \x6162|bytea
select date_larger('2024-01-01'::date, '2024-02-01'::date) as v, pg_typeof(date_larger('2024-01-01'::date, '2024-02-01'::date)) as t;
--> 2024-02-01|date
select date_smaller('2024-01-01'::date, '2024-02-01'::date) as v, pg_typeof(date_smaller('2024-01-01'::date, '2024-02-01'::date)) as t;
--> 2024-01-01|date
select date_mi('2024-02-01'::date, '2024-01-01'::date) as v, pg_typeof(date_mi('2024-02-01'::date, '2024-01-01'::date)) as t;
--> 31|integer
select date_mii('2024-02-01'::date, 3) as v, pg_typeof(date_mii('2024-02-01'::date, 3)) as t;
--> 2024-01-29|date
select date_pli('2024-02-01'::date, 3) as v, pg_typeof(date_pli('2024-02-01'::date, 3)) as t;
--> 2024-02-04|date
select float8_accum('{1,2,0}'::float8[], 5::float8) as v, pg_typeof(float8_accum('{1,2,0}'::float8[], 5::float8)) as t;
--> {2,7,4.5}|double precision[]
select float8_avg('{2,7,4.5}'::float8[]) as v, pg_typeof(float8_avg('{2,7,4.5}'::float8[])) as t;
--> 3.5|double precision
select float8_stddev_pop('{2,7,4.5}'::float8[]) as v, pg_typeof(float8_stddev_pop('{2,7,4.5}'::float8[])) as t;
--> 1.5|double precision
select float8_stddev_samp('{2,7,4.5}'::float8[]) as v, pg_typeof(float8_stddev_samp('{2,7,4.5}'::float8[])) as t;
--> 2.1213203435596424|double precision
select float8_var_pop('{2,7,4.5}'::float8[]) as v, pg_typeof(float8_var_pop('{2,7,4.5}'::float8[])) as t;
--> 2.25|double precision
select float8_var_samp('{2,7,4.5}'::float8[]) as v, pg_typeof(float8_var_samp('{2,7,4.5}'::float8[])) as t;
--> 4.5|double precision
select int2_avg_accum('{1,2}'::bigint[], 5::smallint) as v, pg_typeof(int2_avg_accum('{1,2}'::bigint[], 5::smallint)) as t;
--> {2,7}|bigint[]
select int4_avg_accum('{1,2}'::bigint[], 5) as v, pg_typeof(int4_avg_accum('{1,2}'::bigint[], 5)) as t;
--> {2,7}|bigint[]
select int2_sum(null::bigint, 5::smallint) as v, pg_typeof(int2_sum(null::bigint, 5::smallint)) as t;
--> 5|bigint
select int4_sum(3::bigint, null::integer) as v, pg_typeof(int4_sum(3::bigint, null::integer)) as t;
--> 3|bigint
select int4inc(2147483646) as v, pg_typeof(int4inc(2147483646)) as t;
--> 2147483647|integer
select int8_avg('{3,10}'::bigint[]) as v, pg_typeof(int8_avg('{3,10}'::bigint[])) as t;
--> 3.3333333333333333|numeric
select int8dec(1::bigint) as v, pg_typeof(int8dec(1::bigint)) as t;
--> 0|bigint
select int8inc(1::bigint) as v, pg_typeof(int8inc(1::bigint)) as t;
--> 2|bigint
select interval_div('1 day'::interval, 2::float8) as v, pg_typeof(interval_div('1 day'::interval, 2::float8)) as t;
--> 12:00:00|interval
select interval_larger('1 day'::interval, '30 hours'::interval) as v, pg_typeof(interval_larger('1 day'::interval, '30 hours'::interval)) as t;
--> 30:00:00|interval
select interval_smaller('1 day'::interval, '30 hours'::interval) as v, pg_typeof(interval_smaller('1 day'::interval, '30 hours'::interval)) as t;
--> 1 day|interval
select interval_mi('1 day'::interval, '30 hours'::interval) as v, pg_typeof(interval_mi('1 day'::interval, '30 hours'::interval)) as t;
--> 1 day -30:00:00|interval
select interval_mul('1 day'::interval, 1.5::float8) as v, pg_typeof(interval_mul('1 day'::interval, 1.5::float8)) as t;
--> 1 day 12:00:00|interval
select interval_pl('1 day'::interval, '30 hours'::interval) as v, pg_typeof(interval_pl('1 day'::interval, '30 hours'::interval)) as t;
--> 1 day 30:00:00|interval
select jsonb_concat('{"a": 1}'::jsonb, '{"b": 2}'::jsonb) as v, pg_typeof(jsonb_concat('{"a": 1}'::jsonb, '{"b": 2}'::jsonb)) as t;
--> {"a": 1, "b": 2}|jsonb
select jsonb_contained('[1]'::jsonb, '[1, 2]'::jsonb) as v, pg_typeof(jsonb_contained('[1]'::jsonb, '[1, 2]'::jsonb)) as t;
--> t|boolean
select jsonb_contains('[1]'::jsonb, '[1, 2]'::jsonb) as v, pg_typeof(jsonb_contains('[1]'::jsonb, '[1, 2]'::jsonb)) as t;
--> f|boolean
select network_larger('10.0.0.1'::inet, '10.0.0.0/8'::inet) as v, pg_typeof(network_larger('10.0.0.1'::inet, '10.0.0.0/8'::inet)) as t;
--> 10.0.0.1|inet
select network_smaller('10.0.0.1'::inet, '10.0.0.0/8'::inet) as v, pg_typeof(network_smaller('10.0.0.1'::inet, '10.0.0.0/8'::inet)) as t;
--> 10.0.0.0/8|inet
select numeric_add(1.5, 2.25) as v, pg_typeof(numeric_add(1.5, 2.25)) as t;
--> 3.75|numeric
select numeric_div(1.5, 2.25) as v, pg_typeof(numeric_div(1.5, 2.25)) as t;
--> 0.66666666666666666667|numeric
select numeric_inc(1.5) as v, pg_typeof(numeric_inc(1.5)) as t;
--> 2.5|numeric
select numeric_larger(1.5, 2.25) as v, pg_typeof(numeric_larger(1.5, 2.25)) as t;
--> 2.25|numeric
select numeric_mod(7.5, 2.25) as v, pg_typeof(numeric_mod(7.5, 2.25)) as t;
--> 0.75|numeric
select numeric_mul(1.5, 2.25) as v, pg_typeof(numeric_mul(1.5, 2.25)) as t;
--> 3.375|numeric
select numeric_smaller(1.5, 2.25) as v, pg_typeof(numeric_smaller(1.5, 2.25)) as t;
--> 1.5|numeric
select numeric_sub(1.5, 2.25) as v, pg_typeof(numeric_sub(1.5, 2.25)) as t;
--> -0.75|numeric
select numeric_uminus(1.5) as v, pg_typeof(numeric_uminus(1.5)) as t;
--> -1.5|numeric
select text_larger('a'::text, 'b'::text) as v, pg_typeof(text_larger('a'::text, 'b'::text)) as t;
--> b|text
select text_smaller('a'::text, 'b'::text) as v, pg_typeof(text_smaller('a'::text, 'b'::text)) as t;
--> a|text
select textcat('a'::text, 'b'::text) as v, pg_typeof(textcat('a'::text, 'b'::text)) as t;
--> ab|text
select time_larger('10:00'::time, '11:00'::time) as v, pg_typeof(time_larger('10:00'::time, '11:00'::time)) as t;
--> 11:00:00|time without time zone
select time_smaller('10:00'::time, '11:00'::time) as v, pg_typeof(time_smaller('10:00'::time, '11:00'::time)) as t;
--> 10:00:00|time without time zone
select timestamp_larger('2024-01-01'::timestamp, '2024-02-01'::timestamp) as v, pg_typeof(timestamp_larger('2024-01-01'::timestamp, '2024-02-01'::timestamp)) as t;
--> 2024-02-01 00:00:00|timestamp without time zone
select timestamp_smaller('2024-01-01'::timestamp, '2024-02-01'::timestamp) as v, pg_typeof(timestamp_smaller('2024-01-01'::timestamp, '2024-02-01'::timestamp)) as t;
--> 2024-01-01 00:00:00|timestamp without time zone
select timestamp_mi('2024-01-01'::timestamp, '2024-02-01'::timestamp) as v, pg_typeof(timestamp_mi('2024-01-01'::timestamp, '2024-02-01'::timestamp)) as t;
--> -31 days|interval
select timestamp_mi_interval('2024-01-01'::timestamp, '1 day'::interval) as v, pg_typeof(timestamp_mi_interval('2024-01-01'::timestamp, '1 day'::interval)) as t;
--> 2023-12-31 00:00:00|timestamp without time zone
select timestamp_pl_interval('2024-01-01'::timestamp, '1 day'::interval) as v, pg_typeof(timestamp_pl_interval('2024-01-01'::timestamp, '1 day'::interval)) as t;
--> 2024-01-02 00:00:00|timestamp without time zone
select timestamptz_larger('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz) as v, pg_typeof(timestamptz_larger('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz)) as t;
--> 2024-02-01 00:00:00+00|timestamp with time zone
select timestamptz_smaller('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz) as v, pg_typeof(timestamptz_smaller('2024-01-01+00'::timestamptz, '2024-02-01+00'::timestamptz)) as t;
--> 2024-01-01 00:00:00+00|timestamp with time zone
select tsvector_concat('a:1'::tsvector, 'b:1'::tsvector) as v, pg_typeof(tsvector_concat('a:1'::tsvector, 'b:1'::tsvector)) as t;
--> 'a':1 'b':2|tsvector
select array_larger(array[1, 2], array[1, 3]) as v, pg_typeof(array_larger(array[1, 2], array[1, 3])) as t;
--> {1,3}|integer[]
select array_smaller(array[1, 2], array[1, 3]) as v, pg_typeof(array_smaller(array[1, 2], array[1, 3])) as t;
--> {1,2}|integer[]
select int4pl(2147483647, 1);
--> ERROR 22003: integer out of range
select int2mul(300::smallint, 300::smallint);
--> ERROR 22003: smallint out of range
select int48pl(1, 9223372036854775807);
--> ERROR 22003: bigint out of range
select int4div(1, 0);
--> ERROR 22012: division by zero
select int4um(-2147483648);
--> ERROR 22003: integer out of range
select int2um((-32768)::smallint);
--> ERROR 22003: smallint out of range
select int8dec(-9223372036854775808);
--> ERROR 22003: bigint out of range
select int4inc(2147483647);
--> ERROR 22003: integer out of range
select float8mul(1e300, 1e300);
--> ERROR 22003: value out of range: overflow
select float8_accum('{1,2}', 1);
--> ERROR XX000: float8_accum: expected 3-element float8 array
select int4_avg_accum('{1}', 1);
--> ERROR XX000: expected 2-element int8 array
select int8_avg('{0,0}');
--> NULL
select float8_avg('{0,0,0}');
--> NULL
select float8_var_samp('{1,2,0}');
--> NULL
select int4pl(null, 1);
--> NULL
select textcat('a', null);
--> NULL
select int4_sum(null, null);
--> NULL
select date_mi('2024-01-01', '2023-01-01');
--> 365
select numeric_div(1, 0);
--> ERROR 22012: division by zero
select float8_accum('{0,0,0}', 'infinity');
--> {1,Infinity,NaN}
select float8_accum('{1,1,0}', 'nan');
--> {2,NaN,NaN}
select INT4PL(1, 2);
--> 3
select pg_catalog.int4pl(1, 2);
--> 3
