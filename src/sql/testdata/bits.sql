SELECT B'0101', b'1', B'', pg_typeof(B'0101'), length(B'0101');
--> 0101|1||bit|4
SELECT B'012';
--> ERROR 22P02: "2" is not a valid binary digit
SELECT B'01x';
--> ERROR 22P02: "x" is not a valid binary digit
SELECT '101'::bit, '101'::bit(3), '101'::bit(5), '101'::bit(2), '101'::"bit";
--> 1|101|10100|10|101
SELECT 'x1F'::bit(8), 'b11'::bit(8), 'X1f'::varbit, 'xG'::varbit;
--> ERROR 22P02: "G" is not a valid hexadecimal digit
SELECT 'xG1'::varbit;
--> ERROR 22P02: "G" is not a valid hexadecimal digit
SELECT '101'::varbit, '101'::varbit(2), '101'::bit varying(5), '101'::bit varying;
--> 101|10|101|101
SELECT CAST('101' AS BIT VARYING(2)), CAST(B'101' AS BIT(6));
--> 10|101000
SELECT '1'::bit(0);
--> ERROR 22023: length for type bit must be at least 1
SELECT '1'::varbit(0);
--> ERROR 22023: length for type varbit must be at least 1
SELECT '1'::bit(83886081);
--> ERROR 22023: length for type bit cannot exceed 83886080
SELECT 5::bit(8), 5::bit(2), 5::bit, (-1)::bit(4), (-1)::bigint::bit(70), 44::bit(10);
--> 00000101|01|1|1111|1111111111111111111111111111111111111111111111111111111111111111111111|0000101100
SELECT 5::varbit;
--> ERROR 42846: cannot cast type integer to bit varying
SELECT 5.5::bit(3);
--> ERROR 42846: cannot cast type numeric to bit
SELECT B'101'::int, B'101'::bigint, B'11111111111111111111111111111111'::int, B'1111111111111111111111111111111111'::bigint;
--> 5|5|-1|17179869183
SELECT B'111111111111111111111111111111111'::int;
--> ERROR 22003: integer out of range
SELECT repeat('1', 65)::bit(65)::bigint;
--> ERROR 22003: bigint out of range
SELECT repeat('1', 64)::bit(64)::bigint;
--> -1
SELECT B'101'::smallint;
--> ERROR 42846: cannot cast type bit to smallint
SELECT B'101'::varbit::int;
--> ERROR 42846: cannot cast type bit varying to integer
SELECT B'101'::text, B'101'::varchar(2), B'101' || 'a'::text, 'a'::text || B'101';
--> 101|10|101a|a101
SELECT ('x' || replace(left('018f3c5e-7b1a-7cc3-98c4-dc0c0c07398f', 13), '-', ''))::bit(48)::bigint;
--> 1714704775962
SELECT 'epoch'::timestamptz AT TIME ZONE 'UTC' + ('x' || replace(left('018f3c5e-7b1a-7cc3-98c4-dc0c0c07398f', 13), '-', ''))::bit(48)::bigint * INTERVAL '1 millisecond';
--> 2024-05-03 02:52:55.962
SELECT B'1100' & B'1010', B'1100' | B'1010', B'1100' # B'1010', ~B'1100', pg_typeof(B'1100' & B'1010');
--> 1000|1110|0110|0011|bit
SELECT B'1100' & B'10';
--> ERROR 22026: cannot AND bit strings of different sizes
SELECT B'1100' | B'10';
--> ERROR 22026: cannot OR bit strings of different sizes
SELECT B'1100' # B'10';
--> ERROR 22026: cannot XOR bit strings of different sizes
SELECT B'1100' << 1, B'1100' >> 1, B'1100' << -1, B'1100' >> -1, B'1100' << 9, B'1100' >> 9;
--> 1000|0110|0110|1000|0000|0000
SELECT B'101' || B'01', B'101' || '01', '11' || B'0', pg_typeof(B'101' || B'01');
--> 10101|10101|110|bit varying
SELECT B'101' || NULL, NULL & B'1', B'1' << NULL;
--> NULL|NULL|NULL
SELECT B'101' = B'101', B'101' <> B'1010', B'101' < B'11', B'101' > B'1', B'101' <= B'101', B'0' >= B'00';
--> t|t|t|t|t|f
SELECT B'101' = '101', '101'::varbit = B'101', B'101' = '101'::varbit(3);
--> t|t|t
SELECT B'101' = 5;
--> ERROR 42883: operator does not exist: bit = integer
SELECT B'101' = '101'::text;
--> ERROR 42883: operator does not exist: bit = text
SELECT B'101' & 5;
--> ERROR 42883: operator does not exist: bit & integer
SELECT B'101' + B'1';
--> ERROR 42883: operator does not exist: bit + bit
SELECT -B'101';
--> ERROR 42883: operator does not exist: - bit
SELECT ~'101'::varbit, pg_typeof(~'101'::varbit);
--> 010|bit
SELECT length(B'10101'), bit_length(B'10101'), octet_length(B'101010101'), bit_count(B'10101'), char_length(B'1');
--> ERROR 42883: function char_length(bit) does not exist
SELECT get_bit(B'0101', 1), get_bit(B'0101', 0), set_bit(B'0101', 0, 1), set_bit(B'0101', 1, 0);
--> 1|0|1101|0001
SELECT get_bit(B'0101', 4);
--> ERROR 2202E: bit index 4 out of valid range (0..3)
SELECT get_bit(B'0101', -1);
--> ERROR 2202E: bit index -1 out of valid range (0..3)
SELECT set_bit(B'0101', 4, 1);
--> ERROR 2202E: bit index 4 out of valid range (0..3)
SELECT set_bit(B'0101', 1, 2);
--> ERROR 22023: new bit must be 0 or 1
SELECT get_bit(B'', 0);
--> ERROR 2202E: bit index 0 out of valid range (0..-1)
SELECT substring(B'1101011' FROM 3 FOR 2), substring(B'1101011' FROM 3), substring(B'1101011', -1, 4), substring(B'1101011' FROM 9), substring(B'1101011' FOR 2);
--> 01|01011|11||11
SELECT substring(B'1101' FROM 2 FOR -1);
--> ERROR 22011: negative substring length not allowed
SELECT substring(B'1101', 2, 2147483647), substring('1101'::varbit, 2), pg_typeof(substring('1101'::varbit, 2));
--> 101|101|bit
SELECT overlay(B'1111111' PLACING B'000' FROM 3), overlay(B'1111111' PLACING B'000' FROM 3 FOR 1), overlay(B'11' PLACING B'0' FROM 9);
--> 1100011|110001111|110
SELECT overlay(B'1111111' PLACING B'000' FROM 0);
--> ERROR 22011: negative substring length not allowed
SELECT position(B'01' IN B'1101011'), position(B'' IN B'1'), position(B'11' IN B'00'), position(B'1' IN B''), position(B'000000001' IN B'1100000000100');
--> 3|1|0|0|3
SELECT upper(B'01');
--> ERROR 42883: function upper(bit) does not exist
SELECT min(x) FROM (VALUES (B'1')) t(x);
--> ERROR 42883: function min(bit) does not exist
SELECT bit_and(x), bit_or(x), bit_xor(x), count(DISTINCT x) FROM (VALUES (B'1100'), (B'1010'), (NULL), (B'1010')) t(x);
--> 1000|1110|1100|2
SELECT bit_and(x) FROM (VALUES (B'1100'), (B'10')) t(x);
--> ERROR 22026: cannot AND bit strings of different sizes
SELECT bit_or(x) FROM (VALUES (B'1100')) t(x) WHERE x = B'0';
--> NULL
SELECT x FROM (VALUES (B'1100'), (B'1010'), (B'1'), (B'01'), (NULL), (B'')) t(x) ORDER BY x;
-->
--> 01
--> 1
--> 1010
--> 1100
--> NULL
SELECT x, count(*) FROM (VALUES (B'11'), (B'10'), (B'11')) t(x) GROUP BY x ORDER BY x DESC;
--> 11|2
--> 10|1
SELECT ARRAY[B'1', B'01'], '{1,01}'::varbit[], '{1,0}'::bit(1)[], ARRAY['101'::bit(3)]::text[];
--> {1,01}|{1,01}|{1,0}|{101}
SELECT B'1' IN (B'1', B'0'), B'1' = ANY (ARRAY[B'1', B'0']), B'1' BETWEEN B'0' AND B'11';
--> t|t|t
SELECT coalesce(NULL, B'1'), CASE WHEN true THEN B'1' ELSE '0' END, greatest(B'1', B'01'), nullif(B'1', B'1');
--> 1|1|1|NULL
SELECT coalesce(B'1', 1);
--> ERROR 42804: COALESCE types bit and integer cannot be matched
SELECT to_json(B'101'), json_build_object('a', B'101'), format('%s', B'101'), concat(B'1', 'a');
--> "101"|{"a" : "101"}|101|1a
SELECT format_type(1560, NULL), format_type(1560, 5), format_type(1560, -1), format_type(1562, 5), format_type(1562, -1), format_type(1561, 5), format_type(1563, NULL);
--> bit|bit(5)|"bit"|bit varying(5)|bit varying|bit(5)[]|bit varying[]
SELECT 'bit'::regtype, 'varbit'::regtype, '"bit"'::regtype::oid, 'bit varying'::regtype::oid;
--> bit|bit varying|1560|1562
SELECT typname, typcategory, typispreferred, typarray FROM pg_type WHERE oid IN (1560, 1562) ORDER BY oid;
--> bit|V|f|1561
--> varbit|V|t|1563
CREATE TABLE flags (id INTEGER PRIMARY KEY, b BIT(4), v BIT VARYING(6) DEFAULT B'01', w VARBIT, o BIT);
INSERT INTO flags VALUES (1, B'1010', B'111', B'', B'1'), (2, '0110', DEFAULT, 'xff', '0');
INSERT INTO flags (id, b) VALUES (3, B'101');
--> ERROR 22026: bit string length 3 does not match type bit(4)
INSERT INTO flags (id, b) VALUES (3, '10101');
--> ERROR 22026: bit string length 5 does not match type bit(4)
INSERT INTO flags (id, v) VALUES (3, B'1010101');
--> ERROR 22001: bit string too long for type bit varying(6)
INSERT INTO flags (id, b) VALUES (3, 5);
--> ERROR 42804: column "b" is of type bit but expression is of type integer
INSERT INTO flags (id, b) VALUES (3, 5::bit(4)), (4, B'101'::bit(4)), (5, NULL);
SELECT * FROM flags ORDER BY id;
--> 1|1010|111||1
--> 2|0110|01|11111111|0
--> 3|0101|01|NULL|NULL
--> 4|1010|01|NULL|NULL
--> 5|NULL|01|NULL|NULL
SELECT id FROM flags WHERE b & B'0010' <> B'0000' ORDER BY id;
--> 1
--> 2
--> 4
SELECT id FROM flags WHERE get_bit(b, 0) = 1 ORDER BY id;
--> 1
--> 4
UPDATE flags SET b = b | B'0001', v = v || B'1' WHERE id = 1;
UPDATE flags SET v = v || B'1111' WHERE id = 1;
--> ERROR 22001: bit string too long for type bit varying(6)
SELECT b, v, b::int, v = b FROM flags WHERE id = 1;
--> 1011|1111|11|f
SELECT column_name, data_type, character_maximum_length, udt_name, column_default FROM information_schema.columns WHERE table_name = 'flags' ORDER BY ordinal_position;
--> id|integer|NULL|int4|NULL
--> b|bit|4|bit|NULL
--> v|bit varying|6|varbit|'01'::"bit"
--> w|bit varying|NULL|varbit|NULL
--> o|bit|1|bit|NULL
SELECT attname, format_type(atttypid, atttypmod), atttypmod FROM pg_attribute WHERE attrelid = 'flags'::regclass AND attnum > 0 ORDER BY attnum;
--> id|integer|-1
--> b|bit(4)|4
--> v|bit varying(6)|6
--> w|bit varying|-1
--> o|bit(1)|1
CREATE INDEX flags_b ON flags (b);
CREATE UNIQUE INDEX flags_w ON flags (w, id);
SELECT id FROM flags WHERE b = B'0110';
--> 2
SELECT id FROM flags WHERE b > B'0101' ORDER BY b;
--> 2
--> 4
--> 1
SELECT a.id, c.id FROM flags a JOIN flags c ON a.b = c.v ORDER BY 1, 2;
SELECT a.id, c.id FROM flags a JOIN flags c ON a.b = c.b ORDER BY 1, 2;
--> 1|1
--> 2|2
--> 3|3
--> 4|4
ALTER TABLE flags ALTER COLUMN b TYPE BIT(6);
--> ERROR 22026: bit string length 4 does not match type bit(6)
ALTER TABLE flags ALTER COLUMN b TYPE BIT(6) USING b::bit(6);
ALTER TABLE flags ALTER COLUMN b TYPE TEXT;
SELECT id, b FROM flags ORDER BY id;
--> 1|101100
--> 2|011000
--> 3|010100
--> 4|101000
--> 5|NULL
ALTER TABLE flags ALTER COLUMN b TYPE VARBIT USING b::varbit;
SELECT id, b, pg_typeof(b) FROM flags ORDER BY id;
--> 1|101100|bit varying
--> 2|011000|bit varying
--> 3|010100|bit varying
--> 4|101000|bit varying
--> 5|NULL|bit varying
CREATE FUNCTION mask(bit, n integer) RETURNS bit LANGUAGE sql AS 'SELECT $1 << n';
SELECT mask(B'0011', 1), pg_typeof(mask(B'0011', 1));
--> 0110|bit
SELECT mask('0011', 1);
--> 0110
CREATE VIEW ones AS SELECT id, b FROM flags WHERE w <> B'01' AND b = '1'::bit(1);
CREATE DOMAIN nibble AS BIT(4) CHECK (VALUE <> B'0000');
SELECT '1010'::nibble, '1'::nibble;
--> 1010|1000
SELECT '0'::nibble;
--> ERROR 23514: value for domain nibble violates check constraint "nibble_check"
SELECT B'1'::bytea;
--> ERROR 42846: cannot cast type bit to bytea
SELECT B'1'::boolean;
--> ERROR 42846: cannot cast type bit to boolean
SELECT true::bit;
--> ERROR 42846: cannot cast type boolean to bit
SELECT bit '101', bit(5) '101', varbit '11', bit varying '10';
--> 101|10100|11|10
SELECT NULL::bit(3), NULL::varbit IS NULL;
--> NULL|t
SELECT sum(B'1');
--> ERROR 42883: function sum(bit) does not exist
SELECT bit_length('abc'), octet_length('abc');
--> 24|3
SELECT B'10101'::BIT(3), B'1'::BIT(4);
--> 101|1000
SELECT ('x' || left(replace('01941f29-7c00-7a9a-bd1b-000000000000', '-', ''), 12))::BIT(48)::BIGINT;
--> 1735689600000
SELECT coalesce(B'1', '0'), CASE WHEN true THEN B'1' ELSE '01'::varbit END, B'1' = ANY ('{0,1}'::bit(1)[]);
--> 1|1|t
SELECT varchar(3) 'abcde', numeric(4,1) '12.34';
--> abc|12.3
SELECT B'1' + 1;
--> ERROR 42883: operator does not exist: bit + integer
SELECT -B'1';
--> ERROR 42883: operator does not exist: - bit
SELECT B'1'::real;
--> ERROR 42846: cannot cast type bit to real
SELECT 5::smallint::bit(3);
--> ERROR 42846: cannot cast type smallint to bit
SELECT B'101'::smallint;
--> ERROR 42846: cannot cast type bit to smallint
SELECT 5::bit, 5::bit(2), 5::bit(6), (-1)::bit(40), (-1)::bigint::bit(70);
--> 1|01|000101|1111111111111111111111111111111111111111|1111111111111111111111111111111111111111111111111111111111111111111111
SELECT min(b), max(b) FROM (VALUES (B'1'), (B'01')) AS t(b);
--> ERROR 42883: function min(bit) does not exist
SELECT b, count(*) FROM (VALUES (B'01'), (B'1'), (B'01')) AS t(b) GROUP BY b ORDER BY b;
--> 01|2
--> 1|1
SELECT to_json(B'01'), row_to_json(row(B'01')), array_agg(b) FROM (VALUES (B'01'), (B'1')) AS t(b);
--> "01"|{"f1":"01"}|{01,1}
SELECT B'1' IN ('0', '1'), B'01' BETWEEN '0' AND '1', nullif(B'1', '1'), greatest(B'01', B'1');
--> t|t|NULL|1
SELECT sum(B'1'::integer), length(repeat('1', 100)::bit(80)), octet_length(B'111111111');
--> 1|80|2
SELECT B'101' << '1', B'101' >> '-1', pg_typeof(B'1' || '1'), B'101' << NULL;
--> 010|010|bit varying|NULL
SELECT B'101' & '101'::text;
--> ERROR 42883: operator does not exist: bit & text
SELECT B'101' << '1'::text;
--> ERROR 42883: operator does not exist: bit << text
SELECT B'1' || 1;
--> ERROR 42883: operator does not exist: bit || integer
SELECT DATE '2024-01-01' || B'1';
--> ERROR 42883: operator does not exist: date || bit
SELECT B'1' || 'x'::text, 'x'::text || B'01'::varbit;
--> 1x|x01
SELECT B'1' || 'x';
--> 1
