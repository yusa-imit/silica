SELECT lower('ÉÀ ЯШ ΑΣ İı ẞß Ǆ ǅ'), upper('éà яш ας İı ẞß Ǆ ǅ ŉ ﬁ'), initcap('élan éTÉ яНа привет-МИР x1é ǆ');
--> éà яш ασ iı ßß ǆ ǆ|ÉÀ ЯШ ΑΣ İI ẞß Ǆ Ǆ ŉ ﬁ|Élan Été Яна Привет-Мир X1é Ǆ
SELECT 'É' ILIKE 'é', 'ЯША' ILIKE '%ша%', 'ß' ILIKE 'ẞ', 'É' LIKE 'é', 'éa' ILIKE 'É_', 'Σ' ILIKE 'ς', 'σ' ILIKE 'ς';
--> t|t|t|f|t|f|f
SELECT 'É' ~* 'é', 'ЯША' ~* 'ша', 'É' ~* '[é]', 'é' ~* '[À-Ü]', 'σ' ~* 'ς', 'Σ' ~* 'ς', 'É' ~ '[[:upper:]]', 'é' ~ '[[:lower:]]';
--> t|t|t|t|f|t|t|t
SELECT regexp_replace('ÉCOLE', 'é', 'x', 'i'), regexp_count('ÉéE', 'é', 1, 'i');
--> xCOLE|2
SELECT 'É' SIMILAR TO 'é';
--> f
SELECT to_tsvector('simple', 'ÉCOLE Привет'), to_tsvector('simple', 'École') @@ to_tsquery('simple', 'ÉCOLE');
--> 'école':1 'привет':2|t
SELECT upper('ÿ'), upper('µ'), lower('K'), lower('Å'), upper('ſ'), upper('ᾳ'), lower('ᾼ'), upper('ა'), lower('Ა'), upper('ꭰ'), lower('Ꭰ');
--> Ÿ|Μ|k|å|S|ᾼ|ᾳ|Ა|ა|Ꭰ|ꭰ
SELECT initcap('d''accord, l''été'), initcap(''), lower(''), upper('가나abc'), lower(NULL);
--> D'Accord, L'Été|||가나ABC|NULL
SELECT 'École' LIKE 'éc%', 'École' ILIKE 'éc%', 'École' ILIKE '%LE', 'École' NOT ILIKE 'e%', 'aÉ_' ILIKE 'Aé\_';
--> f|t|t|t|t
SELECT 'straße' ILIKE 'STRASSE', 'straße' ~* 'STRASSE', 'K' ~* 'k', 'k' ~* 'K', 's' ~* 'ſ';
--> f|f|t|t|f
SELECT 'ÀÉÎ' ~ '^[[:upper:]]+$', 'ÀÉÎ' ~* '^[[:lower:]]+$', 'àéî' ~ '[^[:lower:]]', '가' ~ '[[:lower:]]', '가' ~ '[[:upper:]]';
--> t|t|f|f|f
SELECT 'éa' ~* '[^É]', 'é' ~* '[^É]', 'Ж' ~* '[а-я]', 'ж' ~* '[А-Я]', 'Ё' ~* '[а-я]', 'Ω' ~* 'ω', 'ὠ' ~* 'Ὠ';
--> t|f|t|t|f|t|t
SELECT regexp_match('Été', '(É)té', 'i'), regexp_split_to_array('aÉbéc', 'é', 'i'), regexp_replace('Été ÉTÉ', 'été', 'x', 'gi');
--> {É}|{a,b,c}|x x
CREATE TABLE people (id INTEGER, name TEXT, email TEXT);
INSERT INTO people VALUES (1, 'Élodie', 'ELODIE@É.FR'), (2, 'élodie', 'x@y.z'), (3, 'Юрий', 'ю@Я.рф'), (4, 'Straße', 'S@S.DE');
CREATE INDEX people_name ON people (lower(name));
CREATE UNIQUE INDEX people_email ON people (lower(email));
SELECT id FROM people WHERE lower(name) = 'élodie' ORDER BY id;
--> 1
--> 2
SELECT id FROM people WHERE lower(name) = lower('ЮРИЙ');
--> 3
INSERT INTO people VALUES (5, 'x', 'elodie@é.fr');
--> ERROR 23505: duplicate key value violates unique constraint "people_email"
INSERT INTO people VALUES (5, 'x', 'Ю@я.РФ');
--> ERROR 23505: duplicate key value violates unique constraint "people_email"
SELECT upper(name), count(*) FROM people GROUP BY 1 ORDER BY 1;
--> STRAßE|1
--> ÉLODIE|2
--> ЮРИЙ|1
CREATE EXTENSION pg_trgm;
CREATE INDEX people_trgm ON people USING gin (name gin_trgm_ops);
SELECT id FROM people WHERE name ILIKE '%ÉLO%' ORDER BY id;
--> 1
--> 2
SELECT id FROM people WHERE name ~* 'élod' ORDER BY id;
--> 1
--> 2
SELECT id FROM people WHERE name ~* 'ЮРИ';
--> 3
SELECT id FROM people WHERE name ILIKE '%SSE%' OR name ILIKE '%AßE%';
--> 4
