SELECT 'lower(text)'::regprocedure, 870::regprocedure, 1342::regproc, 'now'::regproc;
--> lower(text)|lower(text)|pg_catalog.round|now
SELECT 'lower'::regproc;
--> ERROR 42725: more than one function named "lower"
SELECT to_regproc('lower'), to_regproc('now'), to_regprocedure('round(numeric, integer)'), to_regprocedure('round(text)');
--> NULL|now|round(numeric,integer)|NULL
SELECT 'pg_catalog.now'::regproc, 'public.now'::regproc;
--> ERROR 42883: function "public.now" does not exist
SELECT to_regprocedure('pg_catalog.round(double precision)');
--> round(double precision)
SELECT oid, proname, prokind, provolatile, proisstrict, proretset, pronargs, pronargdefaults, prorettype::regtype, proargtypes, provariadic FROM pg_proc WHERE oid IN (870, 3464, 3059, 3958, 3204, 3305, 3972, 3986, 1299, 2107) ORDER BY oid;
--> 870|lower|f|i|t|f|1|0|text|25|0
--> 1299|now|f|s|t|f|0|0|timestamp with time zone||0
--> 2107|sum|a|i|f|f|1|0|numeric|20|0
--> 3059|concat_ws|f|s|f|f|2|0|text|25 2276|2276
--> 3204|json_to_record|f|s|t|f|1|0|record|114|0
--> 3305|jsonb_set|f|i|t|f|4|1|jsonb|3802 1009 3802 16|0
--> 3464|make_interval|f|i|t|f|7|7|interval|23 23 23 23 23 23 701|0
--> 3958|json_each|f|i|t|t|1|0|record|114|0
--> 3972|percentile_disc|a|i|f|f|2|0|anyelement|701 2283|0
--> 3986|rank|a|i|f|f|1|0|bigint|2276|2276
SELECT oid, proallargtypes, proargmodes, proargnames FROM pg_proc WHERE oid IN (870, 3464, 3059, 3958, 3204, 3305, 3972, 3986, 1299, 2107) ORDER BY oid;
--> 870|NULL|NULL|NULL
--> 1299|NULL|NULL|NULL
--> 2107|NULL|NULL|NULL
--> 3059|{25,2276}|{i,v}|NULL
--> 3204|NULL|NULL|NULL
--> 3305|NULL|NULL|{jsonb_in,path,replacement,create_if_missing}
--> 3464|NULL|NULL|{years,months,weeks,days,hours,mins,secs}
--> 3958|{114,25,114}|{i,o,o}|{from_json,key,value}
--> 3972|NULL|NULL|NULL
--> 3986|{2276}|{v}|NULL
SELECT oid, pg_get_function_arguments(oid), pg_get_function_identity_arguments(oid), pg_get_function_result(oid) FROM pg_proc WHERE oid IN (870, 3464, 3059, 3958, 3204, 3305, 3972, 3986, 1299, 2107) ORDER BY oid;
--> 870|text|text|text
--> 1299|||timestamp with time zone
--> 2107|bigint|bigint|numeric
--> 3059|text, VARIADIC "any"|text, VARIADIC "any"|text
--> 3204|json|json|record
--> 3305|jsonb_in jsonb, path text[], replacement jsonb, create_if_missing boolean DEFAULT true|jsonb_in jsonb, path text[], replacement jsonb, create_if_missing boolean|jsonb
--> 3464|years integer DEFAULT 0, months integer DEFAULT 0, weeks integer DEFAULT 0, days integer DEFAULT 0, hours integer DEFAULT 0, mins integer DEFAULT 0, secs double precision DEFAULT 0.0|years integer, months integer, weeks integer, days integer, hours integer, mins integer, secs double precision|interval
--> 3958|from_json json, OUT key text, OUT value json|from_json json, OUT key text, OUT value json|SETOF record
--> 3972|double precision ORDER BY anyelement|double precision ORDER BY anyelement|anyelement
--> 3986|VARIADIC "any" ORDER BY VARIADIC "any"|VARIADIC "any" ORDER BY VARIADIC "any"|bigint
SELECT pg_get_functiondef(2107);
--> ERROR 42809: "sum" is an aggregate function
SELECT pg_function_is_visible(870), has_function_privilege('lower(text)', 'EXECUTE'), has_function_privilege(870, 'execute');
--> t|t|t
SELECT count(*) > 1000 FROM pg_proc WHERE pronamespace = 'pg_catalog'::regnamespace;
--> t
SELECT typinput, typoutput FROM pg_type WHERE typname IN ('int4', 'text', 'date', 'jsonb') ORDER BY typname;
--> date_in|date_out
--> int4in|int4out
--> jsonb_in|jsonb_out
--> textin|textout
