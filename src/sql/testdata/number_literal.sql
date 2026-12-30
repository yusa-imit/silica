SELECT 0x1F;
--> 31
SELECT 0b101, 0B11;
--> 5|3
SELECT 0o17, 0O7;
--> 15|7
SELECT 1_000, 1_000.500_1, 1_0e1_0, 0x_FF, 0b_1;
--> 1000|1000.5001|100000000000|255|1
SELECT 1__0;
--> ERROR 42601: trailing junk after numeric literal at or near "1__0"
SELECT 1_;
--> ERROR 42601: trailing junk after numeric literal at or near "1_"
SELECT 0b12;
--> ERROR 42601: trailing junk after numeric literal at or near "0b12"
SELECT 0o8;
--> ERROR 42601: trailing junk after numeric literal at or near "0o8"
SELECT 0x;
--> ERROR 42601: invalid hexadecimal integer at or near "0x"
SELECT 100_a;
--> ERROR 42601: trailing junk after numeric literal at or near "100_a"
SELECT '0x1F'::int, ' 0b11 '::int, '1_000'::int, '0o17'::bigint, '-0x10'::smallint;
--> 31|3|1000|15|-16
SELECT '1__0'::int;
--> ERROR 22P02: invalid input syntax for type integer: "1__0"
SELECT '0x1F'::numeric, '1_000.5'::numeric, '1_000'::float8;
--> ERROR 22P02: invalid input syntax for type double precision: "1_000"
SELECT 1234.5::numeric(3,-2), 0.00012::numeric(3,5);
--> 1200|0.00012
CREATE TABLE nn (a numeric(3,-2), b numeric(2,4));
INSERT INTO nn VALUES (12345, 0.00123);
INSERT INTO nn VALUES (99951, 0);
--> ERROR 22003: numeric field overflow
INSERT INTO nn VALUES (0, 0.01);
--> ERROR 22003: numeric field overflow
SELECT * FROM nn;
--> 12300|0.0012
SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'nn'::regclass AND attnum > 0;
--> numeric(3,-2)
--> numeric(2,4)
SELECT numeric_precision, numeric_scale FROM information_schema.columns WHERE table_name = 'nn';
--> 3|2046
--> 2|4
SELECT 1::numeric(3,-1001);
--> ERROR 22023: NUMERIC scale -1001 must be between -1000 and 1000
SELECT 1::numeric(3,1001);
--> ERROR 22023: NUMERIC scale 1001 must be between -1000 and 1000
SELECT pg_typeof(0x7fffffff), pg_typeof(0x80000000), pg_typeof(0x8000000000000000), pg_typeof(0b1), pg_typeof(1_000.5);
--> integer|bigint|numeric|integer|numeric
SELECT 0x7fffffffffffffff, 0x8000000000000000, -0x10, 0xffffffffffffffffffffffff;
--> 9223372036854775807|9223372036854775808|-16|79228162514264337593543950335
SELECT 0x1F / 2, 0b11 * 0o17;
--> 15|45
SELECT '0x8000000000000000'::bigint;
--> ERROR 22003: value "0x8000000000000000" is out of range for type bigint
SELECT '-0x8000000000000000'::bigint, '-0b0'::int;
--> -9223372036854775808|0
SELECT '0x'::int;
--> ERROR 22P02: invalid input syntax for type integer: "0x"
SELECT '0x_'::int;
--> ERROR 22P02: invalid input syntax for type integer: "0x_"
SELECT '0x_1'::int, '0b_1'::int;
--> 1|1
SELECT '_1'::int;
--> ERROR 22P02: invalid input syntax for type integer: "_1"
SELECT '1_'::int;
--> ERROR 22P02: invalid input syntax for type integer: "1_"
SELECT '1e1_0'::numeric, '1_1.2_5e-1'::numeric, '0b11'::numeric, '-0o17'::numeric;
--> 10000000000|1.125|3|-15
SELECT '1._5'::numeric;
--> ERROR 22P02: invalid input syntax for type numeric: "1._5"
SELECT '1e_5'::numeric;
--> ERROR 22P02: invalid input syntax for type numeric: "1e_5"
SELECT '1e+-5'::numeric;
--> ERROR 22P02: invalid input syntax for type numeric: "1e+-5"
SELECT 1._5;
--> ERROR 42601: trailing junk after numeric literal at or near "1._5"
SELECT 0b;
--> ERROR 42601: invalid binary integer at or near "0b"
SELECT 0o;
--> ERROR 42601: invalid octal integer at or near "0o"
SELECT 0x_;
--> ERROR 42601: invalid hexadecimal integer at or near "0x_"
SELECT 0xg;
--> ERROR 42601: trailing junk after numeric literal at or near "0xg"
SELECT 0b1a;
--> ERROR 42601: trailing junk after numeric literal at or near "0b1a"
SELECT 0x1FL;
--> ERROR 42601: trailing junk after numeric literal at or near "0x1FL"
SELECT * FROM generate_series(1, 0b11) AS s LIMIT 0x2;
--> 1
--> 2
CREATE TABLE lengths (a VARCHAR(0x10), b NUMERIC(1_0, 2));
SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'lengths'::regclass AND attnum > 0;
--> character varying(16)
--> numeric(10,2)
SELECT 149.99::numeric(1, -2), 150::numeric(1, -2), -150::numeric(1, -2), 949::numeric(1, -2);
--> 100|200|-200|900
SELECT 950::numeric(1, -2);
--> ERROR 22003: numeric field overflow
SELECT 0::numeric(1, -2), pg_typeof(1::numeric(1, -2));
--> 0|numeric
SELECT 1::numeric(0, 0);
--> ERROR 22023: NUMERIC precision 0 must be between 1 and 1000
SELECT 1::numeric(1001, 0);
--> ERROR 22023: NUMERIC precision 1001 must be between 1 and 1000
SELECT 0.0001::numeric(1, 4), 0.00094::numeric(1, 4);
--> 0.0001|0.0009
