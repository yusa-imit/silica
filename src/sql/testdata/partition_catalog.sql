CREATE TABLE m (id INTEGER NOT NULL, at DATE NOT NULL, name TEXT DEFAULT 'none', PRIMARY KEY (id, at), CONSTRAINT pos CHECK (id > 0)) PARTITION BY RANGE (at);
CREATE TABLE m_2024 PARTITION OF m FOR VALUES FROM ('2024-01-01') TO ('2025-01-01');
CREATE TABLE m_2025 PARTITION OF m FOR VALUES FROM ('2025-01-01') TO ('2026-01-01') PARTITION BY LIST (id);
CREATE TABLE m_2025_a PARTITION OF m_2025 FOR VALUES IN (1, 2);
CREATE TABLE m_rest PARTITION OF m DEFAULT;
CREATE INDEX by_name ON m (name DESC);
CREATE TABLE h (id BIGINT, x INTEGER, y TEXT) PARTITION BY HASH (id, (x + 1));
CREATE TABLE h0 PARTITION OF h FOR VALUES WITH (MODULUS 2, REMAINDER 0);
CREATE TABLE r2 (a INTEGER, b TEXT) PARTITION BY RANGE (a, b);
CREATE TABLE r2a PARTITION OF r2 FOR VALUES FROM (MINVALUE, MINVALUE) TO (5, 'k');
CREATE TABLE empty (id INTEGER) PARTITION BY LIST (id);
SELECT relname, relkind, relispartition, relhassubclass, relam, relhasindex, pg_get_expr(relpartbound, oid) FROM pg_class WHERE relnamespace = 'public'::regnamespace ORDER BY relname;
--> by_name|I|f|t|403|f|NULL
--> empty|p|f|f|0|f|NULL
--> h|p|f|t|0|f|NULL
--> h0|r|t|f|2|f|FOR VALUES WITH (modulus 2, remainder 0)
--> m|p|f|t|0|t|NULL
--> m_2024|r|t|f|2|t|FOR VALUES FROM ('2024-01-01') TO ('2025-01-01')
--> m_2024_name_idx|i|t|f|403|f|NULL
--> m_2024_pkey|i|t|f|403|f|NULL
--> m_2025|p|t|t|0|t|FOR VALUES FROM ('2025-01-01') TO ('2026-01-01')
--> m_2025_a|r|t|f|2|t|FOR VALUES IN (1, 2)
--> m_2025_a_name_idx|i|t|f|403|f|NULL
--> m_2025_a_pkey|i|t|f|403|f|NULL
--> m_2025_name_idx|I|t|t|403|f|NULL
--> m_2025_pkey|I|t|t|403|f|NULL
--> m_pkey|I|f|t|403|f|NULL
--> m_rest|r|t|f|2|t|DEFAULT
--> m_rest_name_idx|i|t|f|403|f|NULL
--> m_rest_pkey|i|t|f|403|f|NULL
--> r2|p|f|t|0|f|NULL
--> r2a|r|t|f|2|f|FOR VALUES FROM (MINVALUE, MINVALUE) TO (5, 'k')
SELECT inhrelid::regclass::text, inhparent::regclass::text, inhseqno, inhdetachpending FROM pg_inherits ORDER BY 1;
--> h0|h|1|f
--> m_2024|m|1|f
--> m_2024_name_idx|by_name|1|f
--> m_2024_pkey|m_pkey|1|f
--> m_2025|m|1|f
--> m_2025_a|m_2025|1|f
--> m_2025_a_name_idx|m_2025_name_idx|1|f
--> m_2025_a_pkey|m_2025_pkey|1|f
--> m_2025_name_idx|by_name|1|f
--> m_2025_pkey|m_pkey|1|f
--> m_rest|m|1|f
--> m_rest_name_idx|by_name|1|f
--> m_rest_pkey|m_pkey|1|f
--> r2a|r2|1|f
SELECT partrelid::regclass::text, partstrat, partnatts, partdefid::regclass::text, partattrs, partcollation, pg_get_expr(partexprs, partrelid), pg_get_partkeydef(partrelid) FROM pg_partitioned_table ORDER BY 1;
--> empty|l|1|-|1|0|NULL|LIST (id)
--> h|h|2|-|1 0|0 0|(x + 1)|HASH (id, ((x + 1)))
--> m|r|1|m_rest|2|0|NULL|RANGE (at)
--> m_2025|l|1|-|1|0|NULL|LIST (id)
--> r2|r|2|-|1 2|0 100|NULL|RANGE (a, b)
SELECT conname, conrelid::regclass::text, contype, conislocal, coninhcount, (SELECT p.conname FROM pg_constraint p WHERE p.oid = c.conparentid), connoinherit FROM pg_constraint c WHERE connamespace = 'public'::regnamespace ORDER BY 2, 1;
--> m_pkey|m|p|t|0|NULL|t
--> pos|m|c|t|0|NULL|f
--> m_2024_pkey|m_2024|p|f|1|m_pkey|f
--> pos|m_2024|c|f|1|NULL|f
--> m_2025_pkey|m_2025|p|f|1|m_pkey|f
--> pos|m_2025|c|f|1|NULL|f
--> m_2025_a_pkey|m_2025_a|p|f|1|m_2025_pkey|f
--> pos|m_2025_a|c|f|1|NULL|f
--> m_rest_pkey|m_rest|p|f|1|m_pkey|f
--> pos|m_rest|c|f|1|NULL|f
SELECT attrelid::regclass::text, attname, attislocal, attinhcount FROM pg_attribute WHERE attrelid IN ('m'::regclass, 'm_2024'::regclass) AND attnum > 0 ORDER BY 1, attnum;
--> m|id|t|0
--> m|at|t|0
--> m|name|t|0
--> m_2024|id|f|1
--> m_2024|at|f|1
--> m_2024|name|f|1
SELECT pg_get_indexdef(indexrelid), indisvalid FROM pg_index WHERE indrelid::regclass::text LIKE 'm%' ORDER BY 1;
--> CREATE INDEX by_name ON ONLY public.m USING btree (name DESC)|t
--> CREATE INDEX m_2024_name_idx ON public.m_2024 USING btree (name DESC)|t
--> CREATE INDEX m_2025_a_name_idx ON public.m_2025_a USING btree (name DESC)|t
--> CREATE INDEX m_2025_name_idx ON ONLY public.m_2025 USING btree (name DESC)|t
--> CREATE INDEX m_rest_name_idx ON public.m_rest USING btree (name DESC)|t
--> CREATE UNIQUE INDEX m_2024_pkey ON public.m_2024 USING btree (id, at)|t
--> CREATE UNIQUE INDEX m_2025_a_pkey ON public.m_2025_a USING btree (id, at)|t
--> CREATE UNIQUE INDEX m_2025_pkey ON ONLY public.m_2025 USING btree (id, at)|t
--> CREATE UNIQUE INDEX m_pkey ON ONLY public.m USING btree (id, at)|t
--> CREATE UNIQUE INDEX m_rest_pkey ON public.m_rest USING btree (id, at)|t
SELECT * FROM pg_partition_tree('m');
--> m|NULL|f|0
--> m_2024|m|t|1
--> m_2025|m|f|1
--> m_rest|m|t|1
--> m_2025_a|m_2025|t|2
SELECT * FROM pg_partition_tree('m_2025');
--> m_2025|m|f|0
--> m_2025_a|m_2025|t|1
SELECT * FROM pg_partition_tree('by_name');
--> by_name|NULL|f|0
--> m_2024_name_idx|by_name|t|1
--> m_2025_name_idx|by_name|f|1
--> m_rest_name_idx|by_name|t|1
--> m_2025_a_name_idx|m_2025_name_idx|t|2
SELECT * FROM pg_partition_tree('m_2024');
--> m_2024|m|t|0
SELECT * FROM pg_partition_tree('empty');
--> empty|NULL|f|0
SELECT * FROM pg_partition_tree('pg_class');
SELECT * FROM pg_partition_ancestors('m_2025_a');
--> m_2025_a
--> m_2025
--> m
SELECT relid FROM pg_partition_ancestors('m_2025_a_pkey') ORDER BY relid::text;
--> m_2025_a_pkey
--> m_2025_pkey
--> m_pkey
SELECT pg_partition_ancestors('m');
--> m
SELECT pg_partition_root('m_2025_a'), pg_partition_root('m'), pg_partition_root('pg_class'), pg_partition_root('m_2025_a_name_idx');
--> m|m|NULL|by_name
SELECT pg_get_partkeydef('m_2024'::regclass);
--> NULL
SELECT table_name, table_type, is_insertable_into FROM information_schema.tables WHERE table_schema = 'public' ORDER BY 1;
--> empty|BASE TABLE|YES
--> h|BASE TABLE|YES
--> h0|BASE TABLE|YES
--> m|BASE TABLE|YES
--> m_2024|BASE TABLE|YES
--> m_2025|BASE TABLE|YES
--> m_2025_a|BASE TABLE|YES
--> m_rest|BASE TABLE|YES
--> r2|BASE TABLE|YES
--> r2a|BASE TABLE|YES
SELECT tablename, hasindexes, hastriggers FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename;
--> empty|f|f
--> h|f|f
--> h0|f|f
--> m|t|f
--> m_2024|t|f
--> m_2025|t|f
--> m_2025_a|t|f
--> m_rest|t|f
--> r2|f|f
--> r2a|f|f
SELECT tablename, indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' ORDER BY 1, 2;
--> m|by_name|CREATE INDEX by_name ON ONLY public.m USING btree (name DESC)
--> m|m_pkey|CREATE UNIQUE INDEX m_pkey ON ONLY public.m USING btree (id, at)
--> m_2024|m_2024_name_idx|CREATE INDEX m_2024_name_idx ON public.m_2024 USING btree (name DESC)
--> m_2024|m_2024_pkey|CREATE UNIQUE INDEX m_2024_pkey ON public.m_2024 USING btree (id, at)
--> m_2025|m_2025_name_idx|CREATE INDEX m_2025_name_idx ON ONLY public.m_2025 USING btree (name DESC)
--> m_2025|m_2025_pkey|CREATE UNIQUE INDEX m_2025_pkey ON ONLY public.m_2025 USING btree (id, at)
--> m_2025_a|m_2025_a_name_idx|CREATE INDEX m_2025_a_name_idx ON public.m_2025_a USING btree (name DESC)
--> m_2025_a|m_2025_a_pkey|CREATE UNIQUE INDEX m_2025_a_pkey ON public.m_2025_a USING btree (id, at)
--> m_rest|m_rest_name_idx|CREATE INDEX m_rest_name_idx ON public.m_rest USING btree (name DESC)
--> m_rest|m_rest_pkey|CREATE UNIQUE INDEX m_rest_pkey ON public.m_rest USING btree (id, at)
SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'm_2024'::regclass ORDER BY 1;
--> CHECK ((id > 0))
--> PRIMARY KEY (id, at)
