SELECT array_length(array_sample(ARRAY[1,2,3,4,5], 3), 1);
--> 3
SELECT array_sample(ARRAY[1,2], 3);
--> ERROR 22023: sample size must be between 0 and 2
SELECT array_sample(ARRAY[1,2], -1);
--> ERROR 22023: sample size must be between 0 and 2
SELECT array_sample('{}'::int[], 0), array_sample(NULL::int[], 1);
--> {}|NULL
SELECT array_length(array_shuffle(ARRAY[1,2,3]), 1), array_shuffle('{}'::text[]);
--> 3|{}
SELECT (SELECT array_agg(x ORDER BY x) FROM unnest(array_shuffle(ARRAY[3,1,2])) x);
--> {1,2,3}
SELECT array_dims(array_shuffle(ARRAY[[1,2],[3,4],[5,6]])), array_dims(array_sample(ARRAY[[1,2],[3,4],[5,6]], 2));
--> [1:3][1:2]|[1:2][1:2]
SELECT pg_typeof(array_shuffle(ARRAY['a'])), pg_typeof(array_sample(ARRAY['a'::varchar], 1));
--> text[]|character varying[]
SELECT pg_typeof(random_normal());
--> double precision
SELECT random_normal(0, -1) IS NOT NULL;
--> t
SELECT erf(0), erf(0.5), erf(1), erf(-1), erf(2.5), erf(6), erf('Infinity'), erf('NaN');
--> 0|0.5204998778130465|0.8427007929497149|-0.8427007929497149|0.999593047982555|1|1|NaN
SELECT erfc(0), erfc(0.5), erfc(1), erfc(-1), erfc(2.5), erfc(10), erfc('-Infinity');
--> 1|0.4795001221869535|0.15729920705028513|1.842700792949715|0.0004069520174449589|2.088487583762545e-45|2
SELECT erf(NULL), erf(1e-10), erfc(26), erf(0.9), erfc(3.7);
--> NULL|1.1283791670955126e-10|5.663192408856143e-296|0.7969082124228322|1.6715105790914596e-07
SELECT pg_input_is_valid('42', 'integer'), pg_input_is_valid('x', 'integer'), pg_input_is_valid('42000000000', 'integer');
--> t|f|f
SELECT pg_input_is_valid('2024-02-30', 'date'), pg_input_is_valid('abc', 'varchar(2)'), pg_input_is_valid('{1,2}', 'integer[]'), pg_input_is_valid('{1,x}', 'integer[]');
--> f|f|t|f
SELECT pg_input_is_valid('1', 'nothing');
--> ERROR 42704: type "nothing" does not exist
SELECT pg_input_is_valid(NULL, 'integer'), pg_input_is_valid('1', NULL);
--> NULL|NULL
SELECT * FROM pg_input_error_info('42', 'integer');
--> NULL|NULL|NULL|NULL
SELECT * FROM pg_input_error_info('x', 'integer');
--> invalid input syntax for type integer: "x"|NULL|NULL|22P02
SELECT * FROM pg_input_error_info('42000000000', 'integer');
--> value "42000000000" is out of range for type integer|NULL|NULL|22003
SELECT * FROM pg_input_error_info('abc', 'varchar(2)');
--> value too long for type character varying(2)|NULL|NULL|22001
SELECT message, sql_error_code FROM pg_input_error_info('1e400', 'float8');
--> "1e400" is out of range for type double precision|22003
SELECT * FROM pg_input_error_info('1234', 'numeric(3,1)');
--> numeric field overflow|A field with precision 3, scale 1 must round to an absolute value less than 10^2.|NULL|22003
SELECT pg_input_error_info('x', 'integer');
--> ("invalid input syntax for type integer: ""x""",,,22P02)
SELECT encode(ltrim('\x0001020300'::bytea, '\x0001'::bytea), 'hex'), encode(rtrim('\x0001020300'::bytea, '\x0003'::bytea), 'hex'), encode(trim(LEADING '\x00'::bytea FROM '\x000100'::bytea), 'hex'), encode(trim(TRAILING '\x00'::bytea FROM '\x000100'::bytea), 'hex');
--> 020300|000102|0100|0001
SELECT SYSTEM_USER IS NULL;
--> t
SELECT has_parameter_privilege('work_mem', 'SET'), has_parameter_privilege('work_mem', 'ALTER SYSTEM'), has_parameter_privilege(current_user, 'work_mem', 'SET WITH GRANT OPTION');
--> t|t|t
SELECT has_parameter_privilege('work_mem', 'SELECT');
--> ERROR 22023: unrecognized privilege type: "SELECT"
SELECT regexp_count('abcabc', 'b'), regexp_instr('abcabc', 'b', 1, 2), regexp_like('abc', 'B', 'i'), regexp_substr('abcabc', 'b.', 1, 2);
--> 2|5|t|bc
SELECT date_add(TIMESTAMPTZ '2024-01-31 10:00+00', INTERVAL '1 month') = TIMESTAMPTZ '2024-02-29 10:00+00', date_subtract(TIMESTAMPTZ '2024-03-31 10:00+00', INTERVAL '1 month') = TIMESTAMPTZ '2024-02-29 10:00+00';
--> t|t
SELECT date_add(TIMESTAMPTZ '2021-10-31 00:00:00+02', '1 day'::interval, 'Europe/Warsaw') = TIMESTAMPTZ '2021-11-01 00:00+01';
--> t
SELECT generate_series(TIMESTAMPTZ '2021-10-31 00:00:00+02', TIMESTAMPTZ '2021-11-02 00:00+01', '1 day'::interval, 'Europe/Warsaw') = TIMESTAMPTZ '2021-10-31 00:00:00+02' LIMIT 1;
--> t
SELECT unnest('{[1,3),[5,8)}'::int4multirange);
--> [1,3)
--> [5,8)
SELECT range_agg(x) FROM (VALUES ('{[1,3)}'::int4multirange), ('{[2,5)}')) t(x);
--> {[1,5)}
SELECT any_value(x) FROM (VALUES (1), (1)) t(x);
--> 1
SELECT string_agg(x, ',') FROM (VALUES ('a')) t(x);
--> a
SELECT '1 year'::interval / 3, 'infinity'::date - 'infinity'::date;
--> ERROR 22008: cannot subtract infinite dates
SELECT starts_with('abc', 'ab'), 'abc' ^@ 'ab';
--> t|t
SELECT setseed(0.7);
-->
SELECT random(), random(), random_normal(), random_normal(10, 2);
--> 0.6430929329734036|0.6329742997255734|0.18338791832457446|9.049692179279111
SELECT setseed(2);
--> ERROR 22023: setseed parameter 2 is out of allowed range [-1,1]
SELECT setseed(-1), setseed(1);
--> |
SELECT random() FROM generate_series(1, 3);
--> 0.3978842227698167
--> 0.7438732417540841
--> 0.3875091442400458
SELECT generate_series(TIMESTAMPTZ '2021-10-30 00:00+02', TIMESTAMPTZ '2021-11-02 00:00+01', '1 day', 'Europe/Warsaw') AT TIME ZONE 'UTC';
--> 2021-10-29 22:00:00
--> 2021-10-30 22:00:00
--> 2021-10-31 23:00:00
--> 2021-11-01 23:00:00
SELECT * FROM generate_series(TIMESTAMPTZ '2021-10-30 00:00+02', TIMESTAMPTZ '2021-11-02 00:00+01', '1 day', NULL);
SELECT array_sample(5, 1);
--> ERROR 42883: function array_sample(integer, integer) does not exist
SELECT ltrim('abc'::bytea);
--> ERROR 42883: function ltrim(bytea) does not exist
SELECT ltrim('abc'::bytea, 'a');
--> \x6263
SELECT trim('  a ');
--> a
CREATE DOMAIN positive AS INTEGER CHECK (VALUE > 0);
SELECT pg_input_is_valid('-1', 'positive'), pg_input_is_valid('1', 'positive'), pg_input_is_valid('x', 'positive');
--> f|t|f
SELECT * FROM pg_input_error_info('-1', 'positive');
--> value for domain positive violates check constraint "positive_check"|NULL|NULL|23514
CREATE TYPE mood AS ENUM ('ok');
SELECT pg_input_is_valid('ok', 'mood'), pg_input_is_valid('bad', 'mood'), pg_input_is_valid('pg_class', 'regclass'), pg_input_is_valid('nix', 'regclass');
--> t|f|t|f
SELECT * FROM pg_input_error_info(NULL, 'integer');
--> NULL|NULL|NULL|NULL
SELECT * FROM (VALUES ('1'), ('x'), (NULL)) t(v) WHERE pg_input_is_valid(v, 'integer');
--> 1
SELECT random_normal(5, 0), random_normal(mean => 2, stddev => 0), random_normal(stddev => 0);
--> 5|2|0
SELECT ltrim('abc'::bytea, 'a') = 'bc'::bytea, trim('  a '), ltrim(NULL::bytea, 'a');
--> t|a|NULL
SELECT rtrim('a'::bytea);
--> ERROR 42883: function rtrim(bytea) does not exist
SELECT 'abc' ^@ 'b', 2 ^ 3, 'abc' ^@ NULL, 'abc' ^@ 'abcd', NOT 'a' ^@ 'a';
--> f|8|NULL|f|f
SELECT round(erf(x)::numeric, 12), round(erfc(x)::numeric, 12) FROM generate_series(-3, 6, 0.25) x;
--> -0.999977909503|1.999977909503
--> -0.999899378078|1.999899378078
--> -0.999593047983|1.999593047983
--> -0.998537283413|1.998537283413
--> -0.995322265019|1.995322265019
--> -0.986671671219|1.986671671219
--> -0.966105146475|1.966105146475
--> -0.922900128256|1.922900128256
--> -0.842700792950|1.842700792950
--> -0.711155633654|1.711155633654
--> -0.520499877813|1.520499877813
--> -0.276326390168|1.276326390168
--> 0.000000000000|1.000000000000
--> 0.276326390168|0.723673609832
--> 0.520499877813|0.479500122187
--> 0.711155633654|0.288844366346
--> 0.842700792950|0.157299207050
--> 0.922900128256|0.077099871744
--> 0.966105146475|0.033894853525
--> 0.986671671219|0.013328328781
--> 0.995322265019|0.004677734981
--> 0.998537283413|0.001462716587
--> 0.999593047983|0.000406952017
--> 0.999899378078|0.000100621922
--> 0.999977909503|0.000022090497
--> 0.999995697221|0.000004302779
--> 0.999999256902|0.000000743098
--> 0.999999886273|0.000000113727
--> 0.999999984583|0.000000015417
--> 0.999999998149|0.000000001851
--> 0.999999999803|0.000000000197
--> 0.999999999982|0.000000000018
--> 0.999999999998|0.000000000002
--> 1.000000000000|0.000000000000
--> 1.000000000000|0.000000000000
--> 1.000000000000|0.000000000000
--> 1.000000000000|0.000000000000
