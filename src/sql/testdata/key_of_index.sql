-- Constraints that take an index which is there. See `answer_file_test.zig`.
CREATE TABLE a (id int NOT NULL, s text, n int);
INSERT INTO a VALUES (1, 'x', 1), (2, 'y', NULL);
CREATE UNIQUE INDEX u1 ON a (id);
CREATE UNIQUE INDEX u2 ON a (s);
CREATE UNIQUE INDEX u3 ON a (s DESC);
CREATE UNIQUE INDEX u4 ON a (lower(s));
CREATE UNIQUE INDEX u5 ON a (id) WHERE id > 5;
CREATE UNIQUE INDEX u6 ON a (n);
CREATE UNIQUE INDEX u7 ON a (id, s);
CREATE INDEX i1 ON a (id);
CREATE TABLE b (id int UNIQUE);
CREATE UNIQUE INDEX bu ON b (id);
COMMENT ON INDEX u1 IS 'the first';
ALTER TABLE a ADD CONSTRAINT a_pk PRIMARY KEY USING INDEX u6;
--> NOTICE: ALTER TABLE / ADD CONSTRAINT USING INDEX will rename index "u6" to "a_pk"
--> ERROR 23502: column "n" of relation "a" contains null values
ALTER TABLE a ADD CONSTRAINT a_pk PRIMARY KEY USING INDEX u1;
--> NOTICE: ALTER TABLE / ADD CONSTRAINT USING INDEX will rename index "u1" to "a_pk"
ALTER TABLE a ADD CONSTRAINT a_s_key UNIQUE USING INDEX u2;
--> NOTICE: ALTER TABLE / ADD CONSTRAINT USING INDEX will rename index "u2" to "a_s_key"
ALTER TABLE a ADD UNIQUE USING INDEX u7;
ALTER TABLE a ADD UNIQUE USING INDEX u7;
--> ERROR 55000: index "u7" is already associated with a constraint
ALTER TABLE a ADD UNIQUE USING INDEX u3;
--> ERROR 42809: index "u3" column number 1 does not have default sorting behavior
ALTER TABLE a ADD UNIQUE USING INDEX u4;
--> ERROR 42809: index "u4" contains expressions
ALTER TABLE a ADD UNIQUE USING INDEX u5;
--> ERROR 42809: "u5" is a partial index
ALTER TABLE a ADD UNIQUE USING INDEX i1;
--> ERROR 42809: "i1" is not a unique index
ALTER TABLE a ADD UNIQUE USING INDEX bu;
--> ERROR 55000: index "bu" does not belong to table "a"
ALTER TABLE a ADD UNIQUE USING INDEX nix;
--> ERROR 42704: index "nix" does not exist
ALTER TABLE a ADD CONSTRAINT x PRIMARY KEY USING INDEX u7;
--> ERROR 55000: index "u7" is already associated with a constraint
ALTER TABLE a ADD CONSTRAINT x UNIQUE USING INDEX u2;
--> ERROR 42704: index "u2" does not exist
ALTER TABLE a ADD CONSTRAINT a_pk UNIQUE USING INDEX u6;
--> NOTICE: ALTER TABLE / ADD CONSTRAINT USING INDEX will rename index "u6" to "a_pk"
--> ERROR 42P07: relation "a_pk" already exists
ALTER TABLE a ADD CONSTRAINT b UNIQUE USING INDEX u6;
--> NOTICE: ALTER TABLE / ADD CONSTRAINT USING INDEX will rename index "u6" to "b"
--> ERROR 42P07: relation "b" already exists
ALTER TABLE a ADD CONSTRAINT u6 UNIQUE USING INDEX u6;
SELECT conname, contype, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'a'::regclass AND contype <> 'n' ORDER BY 1;
--> a_pk|p|PRIMARY KEY (id)
--> a_s_key|u|UNIQUE (s)
--> u6|u|UNIQUE (n)
--> u7|u|UNIQUE (id, s)
SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'a' ORDER BY 1;
--> a_pk|CREATE UNIQUE INDEX a_pk ON public.a USING btree (id)
--> a_s_key|CREATE UNIQUE INDEX a_s_key ON public.a USING btree (s)
--> i1|CREATE INDEX i1 ON public.a USING btree (id)
--> u3|CREATE UNIQUE INDEX u3 ON public.a USING btree (s DESC)
--> u4|CREATE UNIQUE INDEX u4 ON public.a USING btree (lower(s))
--> u5|CREATE UNIQUE INDEX u5 ON public.a USING btree (id) WHERE (id > 5)
--> u6|CREATE UNIQUE INDEX u6 ON public.a USING btree (n)
--> u7|CREATE UNIQUE INDEX u7 ON public.a USING btree (id, s)
SELECT obj_description('a_pk'::regclass);
--> the first
INSERT INTO a VALUES (1, 'z', 5);
--> ERROR 23505: duplicate key value violates unique constraint "a_pk"
INSERT INTO a VALUES (3, 'x', 5);
--> ERROR 23505: duplicate key value violates unique constraint "a_s_key"
INSERT INTO a VALUES (NULL, 'q', 5);
--> ERROR 23502: null value in column "id" of relation "a" violates not-null constraint
INSERT INTO a VALUES (2, 'yy', 9) ON CONFLICT ON CONSTRAINT a_pk DO UPDATE SET n = excluded.n;
SELECT * FROM a ORDER BY id;
--> 1|x|1
--> 2|y|9
ALTER TABLE a DROP CONSTRAINT a_pk;
DROP INDEX a_s_key;
--> ERROR 2BP01: cannot drop index a_s_key because constraint a_s_key on table a requires it
