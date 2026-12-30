CREATE TABLE r1 (a INTEGER, b TEXT, c DATE, d VARCHAR(20), e NUMERIC(10,2), f BIGINT, g BOOLEAN, h TIMESTAMPTZ) PARTITION BY RANGE (a, b, c);
CREATE TABLE r1a PARTITION OF r1 FOR VALUES FROM (1, 'a', '2024-01-01') TO (1, 'b', '2025-01-01');
CREATE TABLE r1b PARTITION OF r1 FOR VALUES FROM (1, 'b', MINVALUE) TO (1, 'b', '2025-01-01');
--> ERROR 42P17: partition "r1b" would overlap partition "r1a"
CREATE TABLE r1c PARTITION OF r1 FOR VALUES FROM (1, 'c', MINVALUE) TO (5, MAXVALUE, MAXVALUE);
CREATE TABLE r1d PARTITION OF r1 FOR VALUES FROM (-7, MINVALUE, MINVALUE) TO (-3, MINVALUE, MINVALUE);
CREATE TABLE r1e PARTITION OF r1 FOR VALUES FROM (7, 'x', '2024-01-01') TO (8, 'x', '2024-01-01') PARTITION BY LIST (d);
CREATE TABLE r1f PARTITION OF r1 FOR VALUES FROM (100, MINVALUE, MINVALUE) TO (MAXVALUE, MAXVALUE, MAXVALUE);
CREATE TABLE r1g PARTITION OF r1 DEFAULT;
CREATE TABLE d1 PARTITION OF r1e FOR VALUES IN ('x', 'y');
CREATE TABLE d2 PARTITION OF r1e FOR VALUES IN ('z') PARTITION BY LIST (e);
CREATE TABLE d3 PARTITION OF r1e FOR VALUES IN (NULL) PARTITION BY LIST (f);
CREATE TABLE d4 PARTITION OF r1e DEFAULT PARTITION BY LIST (g);
CREATE TABLE e1 PARTITION OF d2 FOR VALUES IN (1, 2.5, -3);
CREATE TABLE e2 PARTITION OF d3 FOR VALUES IN (1, 2, -3);
CREATE TABLE e3 PARTITION OF d4 FOR VALUES IN (true);
CREATE TABLE e4 PARTITION OF d4 DEFAULT PARTITION BY RANGE (h);
CREATE TABLE f1 PARTITION OF e4 DEFAULT;
CREATE TABLE f2 PARTITION OF e4 FOR VALUES FROM ('2024-01-01 00:00:00+00') TO (MAXVALUE);
CREATE TABLE lo (a INTEGER) PARTITION BY LIST (a);
CREATE TABLE lo1 PARTITION OF lo DEFAULT;
CREATE TABLE li (a INTEGER) PARTITION BY LIST (a);
CREATE TABLE li1 PARTITION OF li DEFAULT;
CREATE TABLE li2 PARTITION OF li FOR VALUES IN (1);
CREATE TABLE li3 PARTITION OF li FOR VALUES IN (NULL, 5);
SELECT c.relname, pg_get_partition_constraintdef(c.oid) FROM pg_class c WHERE relispartition ORDER BY 1;
--> d1|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND ((a > 7) OR ((a = 7) AND (b > 'x'::text)) OR ((a = 7) AND (b = 'x'::text) AND (c >= '2024-01-01'::date))) AND ((a < 8) OR ((a = 8) AND (b < 'x'::text)) OR ((a = 8) AND (b = 'x'::text) AND (c < '2024-01-01'::date))) AND (d IS NOT NULL) AND ((d)::text = ANY (ARRAY['x'::character varying(20), 'y'::character varying(20)])))
--> d2|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND ((a > 7) OR ((a = 7) AND (b > 'x'::text)) OR ((a = 7) AND (b = 'x'::text) AND (c >= '2024-01-01'::date))) AND ((a < 8) OR ((a = 8) AND (b < 'x'::text)) OR ((a = 8) AND (b = 'x'::text) AND (c < '2024-01-01'::date))) AND (d IS NOT NULL) AND ((d)::text = 'z'::character varying(20)))
--> d3|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND ((a > 7) OR ((a = 7) AND (b > 'x'::text)) OR ((a = 7) AND (b = 'x'::text) AND (c >= '2024-01-01'::date))) AND ((a < 8) OR ((a = 8) AND (b < 'x'::text)) OR ((a = 8) AND (b = 'x'::text) AND (c < '2024-01-01'::date))) AND (d IS NULL))
--> d4|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND ((a > 7) OR ((a = 7) AND (b > 'x'::text)) OR ((a = 7) AND (b = 'x'::text) AND (c >= '2024-01-01'::date))) AND ((a < 8) OR ((a = 8) AND (b < 'x'::text)) OR ((a = 8) AND (b = 'x'::text) AND (c < '2024-01-01'::date))) AND (NOT ((d IS NULL) OR ((d)::text = ANY (ARRAY['x'::character varying(20), 'y'::character varying(20), 'z'::character varying(20)])))))
--> e1|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND ((a > 7) OR ((a = 7) AND (b > 'x'::text)) OR ((a = 7) AND (b = 'x'::text) AND (c >= '2024-01-01'::date))) AND ((a < 8) OR ((a = 8) AND (b < 'x'::text)) OR ((a = 8) AND (b = 'x'::text) AND (c < '2024-01-01'::date))) AND (d IS NOT NULL) AND ((d)::text = 'z'::character varying(20)) AND (e IS NOT NULL) AND (e = ANY (ARRAY[1.00::numeric(10,2), 2.50::numeric(10,2), '-3.00'::numeric(10,2)])))
--> e2|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND ((a > 7) OR ((a = 7) AND (b > 'x'::text)) OR ((a = 7) AND (b = 'x'::text) AND (c >= '2024-01-01'::date))) AND ((a < 8) OR ((a = 8) AND (b < 'x'::text)) OR ((a = 8) AND (b = 'x'::text) AND (c < '2024-01-01'::date))) AND (d IS NULL) AND (f IS NOT NULL) AND (f = ANY (ARRAY['1'::bigint, '2'::bigint, '-3'::bigint])))
--> e3|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND ((a > 7) OR ((a = 7) AND (b > 'x'::text)) OR ((a = 7) AND (b = 'x'::text) AND (c >= '2024-01-01'::date))) AND ((a < 8) OR ((a = 8) AND (b < 'x'::text)) OR ((a = 8) AND (b = 'x'::text) AND (c < '2024-01-01'::date))) AND (NOT ((d IS NULL) OR ((d)::text = ANY (ARRAY['x'::character varying(20), 'y'::character varying(20), 'z'::character varying(20)])))) AND (g IS NOT NULL) AND (g = true))
--> e4|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND ((a > 7) OR ((a = 7) AND (b > 'x'::text)) OR ((a = 7) AND (b = 'x'::text) AND (c >= '2024-01-01'::date))) AND ((a < 8) OR ((a = 8) AND (b < 'x'::text)) OR ((a = 8) AND (b = 'x'::text) AND (c < '2024-01-01'::date))) AND (NOT ((d IS NULL) OR ((d)::text = ANY (ARRAY['x'::character varying(20), 'y'::character varying(20), 'z'::character varying(20)])))) AND (NOT ((g IS NOT NULL) AND (g = true))))
--> f1|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND ((a > 7) OR ((a = 7) AND (b > 'x'::text)) OR ((a = 7) AND (b = 'x'::text) AND (c >= '2024-01-01'::date))) AND ((a < 8) OR ((a = 8) AND (b < 'x'::text)) OR ((a = 8) AND (b = 'x'::text) AND (c < '2024-01-01'::date))) AND (NOT ((d IS NULL) OR ((d)::text = ANY (ARRAY['x'::character varying(20), 'y'::character varying(20), 'z'::character varying(20)])))) AND (NOT ((g IS NOT NULL) AND (g = true))) AND (NOT ((h IS NOT NULL) AND (h >= '2024-01-01 00:00:00+00'::timestamp with time zone))))
--> f2|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND ((a > 7) OR ((a = 7) AND (b > 'x'::text)) OR ((a = 7) AND (b = 'x'::text) AND (c >= '2024-01-01'::date))) AND ((a < 8) OR ((a = 8) AND (b < 'x'::text)) OR ((a = 8) AND (b = 'x'::text) AND (c < '2024-01-01'::date))) AND (NOT ((d IS NULL) OR ((d)::text = ANY (ARRAY['x'::character varying(20), 'y'::character varying(20), 'z'::character varying(20)])))) AND (NOT ((g IS NOT NULL) AND (g = true))) AND (h IS NOT NULL) AND (h >= '2024-01-01 00:00:00+00'::timestamp with time zone))
--> li1|(NOT ((a IS NULL) OR (a = ANY (ARRAY[1, 5]))))
--> li2|((a IS NOT NULL) AND (a = 1))
--> li3|((a IS NULL) OR (a = 5))
--> lo1|NULL
--> r1a|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND (a = 1) AND ((b > 'a'::text) OR ((b = 'a'::text) AND (c >= '2024-01-01'::date))) AND ((b < 'b'::text) OR ((b = 'b'::text) AND (c < '2025-01-01'::date))))
--> r1c|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND ((a > 1) OR ((a = 1) AND (b >= 'c'::text))) AND (a <= 5))
--> r1d|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND (a >= '-7'::integer) AND (a < '-3'::integer))
--> r1e|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND ((a > 7) OR ((a = 7) AND (b > 'x'::text)) OR ((a = 7) AND (b = 'x'::text) AND (c >= '2024-01-01'::date))) AND ((a < 8) OR ((a = 8) AND (b < 'x'::text)) OR ((a = 8) AND (b = 'x'::text) AND (c < '2024-01-01'::date))))
--> r1f|((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND (a >= 100))
--> r1g|(NOT ((a IS NOT NULL) AND (b IS NOT NULL) AND (c IS NOT NULL) AND (((a >= '-7'::integer) AND (a < '-3'::integer)) OR ((a = 1) AND ((b > 'a'::text) OR ((b = 'a'::text) AND (c >= '2024-01-01'::date))) AND ((b < 'b'::text) OR ((b = 'b'::text) AND (c < '2025-01-01'::date)))) OR (((a > 1) OR ((a = 1) AND (b >= 'c'::text))) AND (a <= 5)) OR (((a > 7) OR ((a = 7) AND (b > 'x'::text)) OR ((a = 7) AND (b = 'x'::text) AND (c >= '2024-01-01'::date))) AND ((a < 8) OR ((a = 8) AND (b < 'x'::text)) OR ((a = 8) AND (b = 'x'::text) AND (c < '2024-01-01'::date)))) OR (a >= 100))))
SELECT c.relname, pg_get_expr(c.relpartbound, c.oid) FROM pg_class c WHERE relispartition ORDER BY 1;
--> d1|FOR VALUES IN ('x', 'y')
--> d2|FOR VALUES IN ('z')
--> d3|FOR VALUES IN (NULL)
--> d4|DEFAULT
--> e1|FOR VALUES IN (1.00, 2.50, '-3.00')
--> e2|FOR VALUES IN ('1', '2', '-3')
--> e3|FOR VALUES IN (true)
--> e4|DEFAULT
--> f1|DEFAULT
--> f2|FOR VALUES FROM ('2024-01-01 00:00:00+00') TO (MAXVALUE)
--> li1|DEFAULT
--> li2|FOR VALUES IN (1)
--> li3|FOR VALUES IN (NULL, 5)
--> lo1|DEFAULT
--> r1a|FOR VALUES FROM (1, 'a', '2024-01-01') TO (1, 'b', '2025-01-01')
--> r1c|FOR VALUES FROM (1, 'c', MINVALUE) TO (5, MAXVALUE, MAXVALUE)
--> r1d|FOR VALUES FROM ('-7', MINVALUE, MINVALUE) TO ('-3', MINVALUE, MINVALUE)
--> r1e|FOR VALUES FROM (7, 'x', '2024-01-01') TO (8, 'x', '2024-01-01')
--> r1f|FOR VALUES FROM (100, MINVALUE, MINVALUE) TO (MAXVALUE, MAXVALUE, MAXVALUE)
--> r1g|DEFAULT
SELECT pg_get_partition_constraintdef('li'::regclass);
--> NULL
