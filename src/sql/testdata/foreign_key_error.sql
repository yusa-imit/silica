CREATE TABLE p (a int, b int, c int, UNIQUE (a, b), UNIQUE (c) DEFERRABLE);
CREATE TABLE q (a int PRIMARY KEY DEFERRABLE);
CREATE TABLE s (a int PRIMARY KEY);
CREATE VIEW v AS SELECT 1 AS a;
CREATE TABLE c1 (x int REFERENCES p);
--> ERROR 42704: there is no primary key for referenced table "p"
CREATE TABLE c1 (x int REFERENCES p (a));
--> ERROR 42830: there is no unique constraint matching given keys for referenced table "p"
CREATE TABLE c1 (x int REFERENCES p (a, b));
--> ERROR 42830: number of referencing and referenced columns for foreign key disagree
CREATE TABLE c1 (x int REFERENCES p (z));
--> ERROR 42703: column "z" referenced in foreign key constraint does not exist
CREATE TABLE c1 (x int REFERENCES none (z));
--> ERROR 42P01: relation "none" does not exist
CREATE TABLE c1 (x int, y int, FOREIGN KEY (x, z) REFERENCES p (a, b));
--> ERROR 42703: column "z" referenced in foreign key constraint does not exist
CREATE TABLE c1 (x int, y int, FOREIGN KEY (x, y) REFERENCES p (a, a));
--> ERROR 42830: foreign key referenced-columns list must not contain duplicates
CREATE TABLE c1 (x int, y int, FOREIGN KEY (x, y) REFERENCES p (a));
--> ERROR 42830: there is no unique constraint matching given keys for referenced table "p"
CREATE TABLE c1 (x int, y int, FOREIGN KEY (x) REFERENCES p (b, a));
--> ERROR 42830: number of referencing and referenced columns for foreign key disagree
CREATE TABLE c1 (x int, y int, FOREIGN KEY (x, y) REFERENCES s (a));
--> ERROR 42830: number of referencing and referenced columns for foreign key disagree
CREATE TABLE c1 (x int, y int, FOREIGN KEY (x, y) REFERENCES s);
--> ERROR 42830: number of referencing and referenced columns for foreign key disagree
CREATE TABLE c1 (x int, y int, FOREIGN KEY (x) REFERENCES p (c));
--> ERROR 55000: cannot use a deferrable unique constraint for referenced table "p"
CREATE TABLE c1 (x int, y int, FOREIGN KEY (x) REFERENCES q);
--> ERROR 55000: cannot use a deferrable primary key for referenced table "q"
CREATE TABLE c1 (x text REFERENCES q (a));
--> ERROR 55000: cannot use a deferrable unique constraint for referenced table "q"
CREATE TABLE c1 (x text REFERENCES s (a));
--> ERROR 42804: foreign key constraint "c1_x_fkey" cannot be implemented
CREATE TABLE c1 (x int, y text, CONSTRAINT named FOREIGN KEY (x, y) REFERENCES p (b, a));
--> ERROR 42804: foreign key constraint "named" cannot be implemented
CREATE TABLE c1 (x int REFERENCES v (a));
--> ERROR 42809: referenced relation "v" is not a table
CREATE TABLE c1 (x int REFERENCES v);
--> ERROR 42809: referenced relation "v" is not a table
CREATE TABLE c1 (x int REFERENCES c1);
--> ERROR 42704: there is no primary key for referenced table "c1"
CREATE TABLE c1 (x int REFERENCES c1 (y));
--> ERROR 42703: column "y" referenced in foreign key constraint does not exist
CREATE TABLE c1 (x int REFERENCES s (a), t text);
ALTER TABLE c1 ADD FOREIGN KEY (z) REFERENCES s (a);
--> ERROR 42703: column "z" referenced in foreign key constraint does not exist
ALTER TABLE c1 ADD FOREIGN KEY (x) REFERENCES s (z);
--> ERROR 42703: column "z" referenced in foreign key constraint does not exist
ALTER TABLE c1 ADD FOREIGN KEY (x) REFERENCES p;
--> ERROR 42704: there is no primary key for referenced table "p"
ALTER TABLE c1 ADD FOREIGN KEY (t) REFERENCES s;
--> ERROR 42804: foreign key constraint "c1_t_fkey" cannot be implemented
ALTER TABLE c1 ADD COLUMN u text REFERENCES s;
--> ERROR 42804: foreign key constraint "c1_u_fkey" cannot be implemented
CREATE TABLE c2 (x bigint REFERENCES s, y smallint REFERENCES s, z numeric REFERENCES s);
--> ERROR 42804: foreign key constraint "c2_z_fkey" cannot be implemented
CREATE TABLE c3 (x boolean REFERENCES s);
--> ERROR 42804: foreign key constraint "c3_x_fkey" cannot be implemented
CREATE SEQUENCE sq;
CREATE TABLE c3 (x bigint REFERENCES sq (last_value));
--> ERROR 42809: referenced relation "sq" is not a table
