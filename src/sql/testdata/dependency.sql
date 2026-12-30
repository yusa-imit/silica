CREATE TYPE mood AS ENUM ('ok', 'bad');
CREATE TYPE pair AS (a INTEGER, b mood);
CREATE DOMAIN small AS INTEGER;
CREATE FUNCTION good(n INTEGER) RETURNS BOOLEAN LANGUAGE sql IMMUTABLE AS 'SELECT n > 0';
CREATE FUNCTION feel(a mood) RETURNS pair LANGUAGE sql AS 'SELECT NULL::pair';
CREATE FUNCTION touch() RETURNS TRIGGER LANGUAGE plpgsql AS 'BEGIN RETURN NEW; END';
CREATE SEQUENCE numbers;
CREATE TABLE people (id SERIAL PRIMARY KEY, n INTEGER DEFAULT nextval('numbers'), m small CHECK (good(m)), f mood, p pair);
CREATE TABLE pets (owner INTEGER REFERENCES people, kind TEXT);
CREATE INDEX by_good ON people (good(n));
CREATE VIEW few AS SELECT id, n FROM people WHERE good(n);
CREATE VIEW more AS SELECT s.n, p.kind FROM few s JOIN pets p ON p.owner = s.id;
CREATE MATERIALIZED VIEW kept AS SELECT kind FROM more;
CREATE POLICY by_kind ON pets USING (good(owner) AND kind IN (SELECT 'x' FROM people));
CREATE TRIGGER touched BEFORE UPDATE ON people FOR EACH ROW EXECUTE FUNCTION touch();
CREATE FUNCTION first_of(p people) RETURNS SETOF pets LANGUAGE sql AS 'SELECT * FROM pets';
SELECT DISTINCT r.ev_class::regclass::text, d.refobjid::regclass::text, d.deptype FROM pg_depend d JOIN pg_rewrite r ON r.oid = d.objid WHERE d.classid = 'pg_rewrite'::regclass AND d.refclassid = 'pg_class'::regclass AND r.oid IN (SELECT w.oid FROM pg_rewrite w JOIN pg_class c ON c.oid = w.ev_class WHERE c.relnamespace = 'public'::regnamespace) ORDER BY 1, 2, 3;
--> few|few|i
--> few|people|n
--> kept|kept|i
--> kept|more|n
--> more|few|n
--> more|more|i
--> more|pets|n
SELECT DISTINCT r.ev_class::regclass::text, p.proname FROM pg_depend d JOIN pg_rewrite r ON r.oid = d.objid JOIN pg_proc p ON p.oid = d.refobjid WHERE d.classid = 'pg_rewrite'::regclass AND d.refclassid = 'pg_proc'::regclass AND p.pronamespace = 'public'::regnamespace ORDER BY 1, 2;
--> few|good
SELECT a.adrelid::regclass, a.adnum, d.refobjid::regclass, d.deptype FROM pg_depend d JOIN pg_attrdef a ON a.oid = d.objid WHERE d.classid = 'pg_attrdef'::regclass AND d.refclassid = 'pg_class'::regclass ORDER BY 1, 2, 3;
--> people|1|people_id_seq|n
--> people|1|people|a
--> people|2|numbers|n
--> people|2|people|a
SELECT c.conname, p.proname, d.deptype FROM pg_depend d JOIN pg_constraint c ON c.oid = d.objid JOIN pg_proc p ON p.oid = d.refobjid WHERE d.classid = 'pg_constraint'::regclass AND d.refclassid = 'pg_proc'::regclass ORDER BY 1, 2;
--> people_m_check|good|n
SELECT DISTINCT d.objid::regclass, p.proname, d.deptype FROM pg_depend d JOIN pg_proc p ON p.oid = d.refobjid WHERE d.classid = 'pg_class'::regclass AND d.refclassid = 'pg_proc'::regclass AND p.pronamespace = 'public'::regnamespace ORDER BY 1, 2;
--> by_good|good|n
SELECT DISTINCT o.polname, d.refobjid::regclass::text, d.deptype FROM pg_depend d JOIN pg_policy o ON o.oid = d.objid WHERE d.classid = 'pg_policy'::regclass AND d.refclassid = 'pg_class'::regclass AND (d.deptype = 'a' OR d.refobjid <> o.polrelid) ORDER BY 1, 2, 3;
--> by_kind|people|n
--> by_kind|pets|a
SELECT DISTINCT o.polname, p.proname, d.deptype FROM pg_depend d JOIN pg_policy o ON o.oid = d.objid JOIN pg_proc p ON p.oid = d.refobjid WHERE d.classid = 'pg_policy'::regclass AND d.refclassid = 'pg_proc'::regclass AND p.pronamespace = 'public'::regnamespace ORDER BY 1, 2;
--> by_kind|good|n
SELECT t.tgname, p.proname, d.deptype FROM pg_depend d JOIN pg_trigger t ON t.oid = d.objid JOIN pg_proc p ON p.oid = d.refobjid WHERE d.classid = 'pg_trigger'::regclass AND d.refclassid = 'pg_proc'::regclass AND NOT t.tgisinternal ORDER BY 1, 2;
--> touched|touch|n
SELECT DISTINCT p.proname, d.refobjid::regtype::text, d.deptype FROM pg_depend d JOIN pg_proc p ON p.oid = d.objid WHERE d.classid = 'pg_proc'::regclass AND d.refclassid = 'pg_type'::regclass AND p.pronamespace = 'public'::regnamespace ORDER BY 1, 2;
--> feel|mood|n
--> feel|pair|n
--> first_of|people|n
--> first_of|pets|n
SELECT DISTINCT d.objid::regclass::text, d.objsubid, d.refobjid::regtype::text, d.deptype FROM pg_depend d JOIN pg_type t ON t.oid = d.refobjid WHERE d.classid = 'pg_class'::regclass AND d.refclassid = 'pg_type'::regclass AND t.typnamespace = 'public'::regnamespace AND d.objid IN (SELECT oid FROM pg_class WHERE relkind IN ('r', 'c')) ORDER BY 1, 2, 3;
--> pair|0|pair|i
--> pair|2|mood|n
--> people|3|small|n
--> people|4|mood|n
--> people|5|pair|n
SELECT rulename, ev_class::regclass::text, ev_type, is_instead, ev_enabled FROM pg_rewrite WHERE ev_class IN (SELECT oid FROM pg_class WHERE relnamespace = 'public'::regnamespace) ORDER BY 2;
--> _RETURN|few|1|t|O
--> _RETURN|kept|1|t|O
--> _RETURN|more|1|t|O
CREATE EXTENSION pg_trgm;
SELECT DISTINCT e.extname, o.opcname, d.deptype FROM pg_depend d JOIN pg_extension e ON e.oid = d.refobjid JOIN pg_opclass o ON o.oid = d.objid WHERE d.classid = 'pg_opclass'::regclass AND d.refclassid = 'pg_extension'::regclass AND o.opcname LIKE '%gin%';
--> pg_trgm|gin_trgm_ops|e
