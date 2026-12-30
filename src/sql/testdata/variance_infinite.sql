SELECT var_pop('inf'::float8), var_samp('inf'::float8), var_pop('nan'::float8), stddev_pop('nan'::float4), variance('inf'::float4);
--> NaN|NULL|NaN|NaN|NULL
SELECT var_pop(x), var_samp(x), sum(x), avg(x) from (values ('inf'::float8), (1)) v(x);
--> NaN|NaN|Infinity|Infinity
SELECT var_pop(x::numeric), var_samp(x::numeric), sum(x::numeric), avg(x::numeric) from (values ('inf'::float8), (1)) v(x);
--> NaN|NaN|Infinity|Infinity
SELECT var_pop('inf'::numeric), var_samp('inf'::numeric), stddev_pop('nan'::numeric), stddev_samp('nan'::numeric);
--> NaN|NULL|NaN|NULL
SELECT corr(x, x), covar_pop(x, x), regr_slope(x, 1) from (values ('inf'::float8), (1)) v(x);
--> NaN|NaN|NULL
SELECT covar_pop(1::float8,'inf'::float8), covar_samp(3::float8,'nan'::float8), covar_pop(1,1), regr_r2(1,1);
--> NaN|NULL|0|NULL
