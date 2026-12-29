CREATE SCHEMA app;
CREATE TYPE app.mood AS ENUM ('ok', 'bad');
CREATE DOMAIN app.small AS INTEGER CHECK (VALUE < 100);
CREATE FUNCTION app.good(n INTEGER, m INTEGER DEFAULT 5) RETURNS BOOLEAN LANGUAGE sql IMMUTABLE AS 'SELECT n > m';
CREATE FUNCTION touch() RETURNS TRIGGER LANGUAGE plpgsql AS 'BEGIN RETURN NEW; END';
CREATE FUNCTION later(a app.mood, VARIADIC b INTEGER[]) RETURNS INTEGER LANGUAGE sql AS 'SELECT 1';
CREATE SEQUENCE app.numbers;
CREATE TABLE people (id INTEGER PRIMARY KEY DEFAULT nextval('app.numbers'), name TEXT NOT NULL, feels app.mood DEFAULT 'ok', n app.small, m INTEGER, CONSTRAINT m_good CHECK (app.good(m, 2)), CONSTRAINT m_range CHECK (m < 50));
CREATE TABLE app.pets (id SERIAL PRIMARY KEY, owner INTEGER REFERENCES people ON DELETE CASCADE, kind TEXT, UNIQUE (owner, kind));
CREATE INDEX by_lower ON people (lower(name));
CREATE INDEX by_part ON people (m) WHERE app.good(m, 3);
CREATE INDEX by_name ON people (name DESC NULLS LAST);
CREATE TRIGGER touched BEFORE UPDATE ON people FOR EACH ROW EXECUTE FUNCTION touch();
SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE contype <> 'n' AND conrelid <> 0 AND connamespace <> 'pg_catalog'::regnamespace ORDER BY conname;
--> m_good|CHECK (app.good(m, 2))
--> m_range|CHECK ((m < 50))
--> people_pkey|PRIMARY KEY (id)
--> pets_owner_fkey|FOREIGN KEY (owner) REFERENCES people(id) ON DELETE CASCADE
--> pets_owner_kind_key|UNIQUE (owner, kind)
--> pets_pkey|PRIMARY KEY (id)
SELECT indexname, indexdef FROM pg_indexes WHERE schemaname IN ('public', 'app') ORDER BY indexname;
--> by_lower|CREATE INDEX by_lower ON public.people USING btree (lower(name))
--> by_name|CREATE INDEX by_name ON public.people USING btree (name DESC NULLS LAST)
--> by_part|CREATE INDEX by_part ON public.people USING btree (m) WHERE app.good(m, 3)
--> people_pkey|CREATE UNIQUE INDEX people_pkey ON public.people USING btree (id)
--> pets_owner_kind_key|CREATE UNIQUE INDEX pets_owner_kind_key ON app.pets USING btree (owner, kind)
--> pets_pkey|CREATE UNIQUE INDEX pets_pkey ON app.pets USING btree (id)
SELECT pg_get_triggerdef(oid) FROM pg_trigger WHERE NOT tgisinternal;
--> CREATE TRIGGER touched BEFORE UPDATE ON public.people FOR EACH ROW EXECUTE FUNCTION touch()
SELECT attrelid::regclass, attname, pg_get_expr(adbin, adrelid) FROM pg_attrdef d JOIN pg_attribute a ON a.attrelid = d.adrelid AND a.attnum = d.adnum ORDER BY attrelid::regclass::text, 2;
--> app.pets|id|nextval('app.pets_id_seq'::regclass)
--> people|feels|'ok'::app.mood
--> people|id|nextval('app.numbers'::regclass)
SELECT proname, pg_get_function_arguments(oid), pg_get_function_identity_arguments(oid), pg_get_function_result(oid) FROM pg_proc WHERE proname IN ('good', 'touch', 'later') ORDER BY proname;
--> good|n integer, m integer DEFAULT 5|n integer, m integer|boolean
--> later|a app.mood, VARIADIC b integer[]|a app.mood, VARIADIC b integer[]|integer
--> touch|||trigger
SET search_path TO '';
SHOW search_path;
--> ""
SELECT conname, pg_get_constraintdef(oid) FROM pg_catalog.pg_constraint WHERE contype <> 'n' AND conrelid <> 0 AND connamespace <> 'pg_catalog'::regnamespace ORDER BY conname;
--> m_good|CHECK (app.good(m, 2))
--> m_range|CHECK ((m < 50))
--> people_pkey|PRIMARY KEY (id)
--> pets_owner_fkey|FOREIGN KEY (owner) REFERENCES public.people(id) ON DELETE CASCADE
--> pets_owner_kind_key|UNIQUE (owner, kind)
--> pets_pkey|PRIMARY KEY (id)
SELECT indexname, indexdef FROM pg_catalog.pg_indexes WHERE schemaname IN ('public', 'app') ORDER BY indexname;
--> by_lower|CREATE INDEX by_lower ON public.people USING btree (lower(name))
--> by_name|CREATE INDEX by_name ON public.people USING btree (name DESC NULLS LAST)
--> by_part|CREATE INDEX by_part ON public.people USING btree (m) WHERE app.good(m, 3)
--> people_pkey|CREATE UNIQUE INDEX people_pkey ON public.people USING btree (id)
--> pets_owner_kind_key|CREATE UNIQUE INDEX pets_owner_kind_key ON app.pets USING btree (owner, kind)
--> pets_pkey|CREATE UNIQUE INDEX pets_pkey ON app.pets USING btree (id)
SELECT pg_get_triggerdef(oid) FROM pg_catalog.pg_trigger WHERE NOT tgisinternal;
--> CREATE TRIGGER touched BEFORE UPDATE ON public.people FOR EACH ROW EXECUTE FUNCTION public.touch()
SELECT attrelid::regclass, attname, pg_get_expr(adbin, adrelid) FROM pg_attrdef d JOIN pg_attribute a ON a.attrelid = d.adrelid AND a.attnum = d.adnum ORDER BY attrelid::regclass::text, 2;
--> app.pets|id|nextval('app.pets_id_seq'::regclass)
--> public.people|feels|'ok'::app.mood
--> public.people|id|nextval('app.numbers'::regclass)
SELECT proname, pg_get_function_arguments(oid), pg_get_function_identity_arguments(oid), pg_get_function_result(oid) FROM pg_proc WHERE proname IN ('good', 'touch', 'later') ORDER BY proname;
--> good|n integer, m integer DEFAULT 5|n integer, m integer|boolean
--> later|a app.mood, VARIADIC b integer[]|a app.mood, VARIADIC b integer[]|integer
--> touch|||trigger
SELECT attname, format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = 'public.people'::regclass AND attnum > 0 ORDER BY attnum;
--> id|integer
--> name|text
--> feels|app.mood
--> n|app.small
--> m|integer
SELECT setval('app.numbers'::regclass, 7);
--> 7
INSERT INTO public.people (name, m) VALUES ('Ann', 9);
UPDATE public.people SET m = 10;
UPDATE public.people SET m = 60;
--> ERROR 23514: new row for relation "people" violates check constraint "m_range"
SELECT * FROM public.people;
--> 8|Ann|ok|NULL|10
SELECT * FROM people;
--> ERROR 42P01: relation "people" does not exist
SET search_path TO app;
SELECT 'pets'::regclass, 'public.people'::regclass, 'mood'::regtype;
--> pets|public.people|mood
RESET search_path;
DROP TABLE people, app.pets;
DROP FUNCTION later;
DROP FUNCTION touch;
DROP FUNCTION app.good;
DROP TYPE app.mood;
DROP DOMAIN app.small;
DROP SEQUENCE app.numbers;
DROP SCHEMA app;
DROP DATABASE silica_no_name;
--> ERROR 3D000: database "silica_no_name" does not exist
