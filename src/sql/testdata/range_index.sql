CREATE EXTENSION btree_gist;
CREATE TABLE booking (id serial PRIMARY KEY, room int, during tstzrange, price numrange);
CREATE INDEX ON booking USING gist (room, during);
CREATE INDEX ON booking USING gist (price range_ops) WHERE room > 1;
CREATE INDEX ON booking USING gist (range_merge(during, 'empty'));
INSERT INTO booking (room, during, price) SELECT n % 4, tstzrange('2024-03-01 00:00+00'::timestamptz + n * interval '1 hour', '2024-03-01 00:00+00'::timestamptz + (n + 1 + n % 5) * interval '1 hour'), numrange(n, n + 0.5, '[]') FROM generate_series(1, 200) n;
INSERT INTO booking (room, during, price) VALUES (1, 'empty', 'empty'), (2, NULL, NULL), (3, '(,)', '(,)');
SET timezone = 'UTC';
SELECT id, room, during FROM booking WHERE during && '[2024-03-02 04:30+00,2024-03-02 05:30+00)' AND room = 1 ORDER BY id;
--> 29|1|["2024-03-02 05:00:00+00","2024-03-02 10:00:00+00")
SELECT id FROM booking WHERE during @> timestamptz '2024-03-02 04:30+00' AND room IN (1, 3) ORDER BY id;
--> 27
--> 203
SELECT id FROM booking WHERE price @> 5.25 AND room > 1 ORDER BY id;
--> 203
SELECT id FROM booking WHERE price @> 6 AND room > 1 ORDER BY id;
--> ERROR 42883: operator does not exist: numrange @> integer
SELECT id FROM booking WHERE price <@ numrange(5, 9) AND room > 1 ORDER BY id;
--> 6
--> 7
SELECT id FROM booking WHERE price = '[6,6.5]' AND room > 1 ORDER BY id;
--> 6
SELECT id FROM booking WHERE range_merge(during, 'empty') << tstzrange('2024-03-01 05:00+00', NULL) ORDER BY id;
--> 1
--> 2
SELECT id FROM booking WHERE during -|- '[2024-03-02 04:00+00,2024-03-02 05:00+00)' AND room = 2 ORDER BY id;
--> 26
UPDATE booking SET price = NULL WHERE price && numrange(6, 7) AND room > 1;
DELETE FROM booking WHERE room = 3 AND during @> timestamptz '2024-03-03 04:30+00';
SELECT count(*) FROM booking;
--> 201
SELECT id FROM booking WHERE price @> 6.1 AND room > 1 ORDER BY id;
SELECT indexdef FROM pg_indexes WHERE tablename = 'booking' AND indexname <> 'booking_range_merge_idx' ORDER BY indexname;
--> CREATE UNIQUE INDEX booking_pkey ON public.booking USING btree (id)
--> CREATE INDEX booking_price_idx ON public.booking USING gist (price) WHERE (room > 1)
--> CREATE INDEX booking_room_during_idx ON public.booking USING gist (room, during)
SELECT c.relname, o.opcname FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid JOIN pg_opclass o ON o.oid = i.indclass[0] WHERE i.indrelid = 'booking'::regclass ORDER BY 1;
--> booking_pkey|int4_ops
--> booking_price_idx|range_ops
--> booking_range_merge_idx|range_ops
--> booking_room_during_idx|gist_int4_ops
CREATE INDEX ON booking USING gist (during DESC);
--> ERROR 0A000: access method "gist" does not support ASC/DESC options
CREATE INDEX ON booking USING gist (during NULLS LAST);
--> ERROR 0A000: access method "gist" does not support NULLS FIRST/LAST options
CREATE UNIQUE INDEX ON booking USING gist (during);
--> ERROR 0A000: access method "gist" does not support unique indexes
CREATE INDEX ON booking USING gist (price multirange_ops);
--> ERROR 42804: operator class "multirange_ops" does not accept data type numrange
CREATE INDEX numbers ON booking USING gist (id gist_int4_ops, price);
CREATE INDEX ON booking USING gist (id gist_text_ops);
--> ERROR 42804: operator class "gist_text_ops" does not accept data type integer
SELECT id FROM booking WHERE id = 17 AND price @> 17.5;
--> 17
DROP INDEX numbers;
CREATE TABLE plan (id int PRIMARY KEY, days datemultirange);
INSERT INTO plan VALUES (1, '{[2024-01-01,2024-01-05),[2024-02-01,2024-02-03)}'), (2, '{}'), (3, '{[2024-01-10,)}'), (4, NULL);
CREATE INDEX plan_days ON plan USING gist (days);
SELECT id FROM plan WHERE days @> date '2024-02-02' ORDER BY id;
--> 1
--> 3
SELECT id FROM plan WHERE days && daterange('2024-01-06', '2024-01-20') ORDER BY id;
--> 3
SELECT id FROM plan WHERE days <@ '{[2023-01-01,2024-03-01)}'::datemultirange ORDER BY id;
--> 1
--> 2
ALTER TABLE plan ADD COLUMN whole daterange;
UPDATE plan SET whole = range_merge(days);
CREATE INDEX plan_whole ON plan USING gist (whole);
SELECT id FROM plan WHERE whole @> date '2024-01-20' ORDER BY id;
--> 1
--> 3
TRUNCATE plan;
SELECT count(*) FROM plan WHERE whole @> date '2024-01-20';
--> 0
CREATE TABLE copy (LIKE booking INCLUDING ALL);
SELECT indexdef FROM pg_indexes WHERE tablename = 'copy' AND indexname <> 'copy_range_merge_idx' ORDER BY indexname;
--> CREATE UNIQUE INDEX copy_pkey ON public.copy USING btree (id)
--> CREATE INDEX copy_price_idx ON public.copy USING gist (price) WHERE (room > 1)
--> CREATE INDEX copy_room_during_idx ON public.copy USING gist (room, during)
