-- What psql, drivers and ORMs ask about the tables of a database, with the answers of PostgreSQL 16.
-- `system_catalog_test.zig` runs them. A line that begins with `-->` is a row of the answer.

CREATE TYPE mood AS ENUM ('sad','ok');
CREATE TABLE users (id SERIAL PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE, m mood DEFAULT 'ok',
    n NUMERIC(10,2) CHECK (n > 0.5), tags TEXT[], at TIMESTAMPTZ DEFAULT now(), c CHAR(3), r REAL,
    s SMALLINT DEFAULT 3, j JSONB DEFAULT '{}', b BOOLEAN DEFAULT false, d DATE, "Odd name" TEXT
    DEFAULT 'x', u UUID, ts TIMESTAMP(3), f DOUBLE PRECISION, by BYTEA);
CREATE TABLE posts (id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY, user_id INTEGER REFERENCES
    users(id) ON DELETE CASCADE, title TEXT, len INTEGER GENERATED ALWAYS AS (length(title))
    STORED);
CREATE INDEX posts_user ON posts (user_id, title);
CREATE UNIQUE INDEX posts_incl ON posts (title) INCLUDE (len);
CREATE TABLE tags (a INTEGER, b INTEGER, PRIMARY KEY (a, b), CONSTRAINT fk2 FOREIGN KEY (a)
    REFERENCES posts (id) ON UPDATE CASCADE ON DELETE SET NULL DEFERRABLE INITIALLY DEFERRED);
CREATE VIEW v AS SELECT id, email FROM users WHERE id > 1;
COMMENT ON TABLE users IS 'people';
COMMENT ON COLUMN users.email IS 'where to write';
CREATE SEQUENCE lone INCREMENT 5 MAXVALUE 1000 CYCLE;
CREATE FUNCTION addone(x INTEGER) RETURNS INTEGER LANGUAGE sql AS 'SELECT x + 1';

--- Django: tables
SELECT c.relname, CASE WHEN c.relispartition THEN 'p' WHEN c.relkind IN ('m', 'v') THEN 'v' ELSE
    't' END, obj_description(c.oid, 'pg_class')
FROM pg_catalog.pg_class c LEFT JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
WHERE c.relkind IN ('f', 'm', 'p', 'r', 'v') AND n.nspname NOT IN ('pg_catalog', 'pg_toast') AND
    pg_catalog.pg_table_is_visible(c.oid) ORDER BY 1;
--> posts|t|NULL
--> tags|t|NULL
--> users|t|people
--> v|v|NULL

--- Django: columns
SELECT a.attname AS column_name, NOT (a.attnotnull OR (t.typtype = 'd' AND t.typnotnull)) AS
    is_nullable, pg_get_expr(ad.adbin, ad.adrelid) AS column_default,
 CASE WHEN collname = 'default' THEN NULL ELSE collname END AS collation, a.attidentity != '' AS
    is_autofield, col_description(a.attrelid, a.attnum) AS column_comment
FROM pg_attribute a LEFT JOIN pg_attrdef ad ON a.attrelid = ad.adrelid AND a.attnum = ad.adnum LEFT
    JOIN pg_collation co ON a.attcollation = co.oid
JOIN pg_type t ON a.atttypid = t.oid JOIN pg_class c ON a.attrelid = c.oid JOIN pg_namespace n ON
    c.relnamespace = n.oid
WHERE c.relkind IN ('f', 'm', 'p', 'r', 'v') AND c.relname = 'users' AND n.nspname NOT IN
    ('pg_catalog', 'pg_toast') AND pg_catalog.pg_table_is_visible(c.oid) AND a.attnum > 0 ORDER BY
    a.attnum;
--> id|f|nextval('users_id_seq'::regclass)|NULL|f|NULL
--> email|f|NULL|NULL|f|where to write
--> m|t|'ok'::mood|NULL|f|NULL
--> n|t|NULL|NULL|f|NULL
--> tags|t|NULL|NULL|f|NULL
--> at|t|now()|NULL|f|NULL
--> c|t|NULL|NULL|f|NULL
--> r|t|NULL|NULL|f|NULL
--> s|t|3|NULL|f|NULL
--> j|t|'{}'::jsonb|NULL|f|NULL
--> b|t|false|NULL|f|NULL
--> d|t|NULL|NULL|f|NULL
--> Odd name|t|'x'::text|NULL|f|NULL
--> u|t|NULL|NULL|f|NULL
--> ts|t|NULL|NULL|f|NULL
--> f|t|NULL|NULL|f|NULL
--> by|t|NULL|NULL|f|NULL

--- Django: sequences
SELECT s.relname AS sequence_name, a.attname AS colname FROM pg_class s JOIN pg_depend d ON d.objid
    = s.oid AND d.classid = 'pg_class'::regclass AND d.refclassid = 'pg_class'::regclass
JOIN pg_attribute a ON d.refobjid = a.attrelid AND d.refobjsubid = a.attnum JOIN pg_class tbl ON
    tbl.oid = d.refobjid AND tbl.relname = 'users' AND pg_catalog.pg_table_is_visible(tbl.oid)
    WHERE s.relkind = 'S';
--> users_id_seq|id

--- Django: relations
SELECT a1.attname, c2.relname, a2.attname, con.confdeltype FROM pg_constraint con LEFT JOIN
    pg_class c1 ON con.conrelid = c1.oid LEFT JOIN pg_class c2 ON con.confrelid = c2.oid
LEFT JOIN pg_attribute a1 ON c1.oid = a1.attrelid AND a1.attnum = con.conkey[1] LEFT JOIN
    pg_attribute a2 ON c2.oid = a2.attrelid AND a2.attnum = con.confkey[1]
WHERE c1.relname = 'posts' AND con.contype = 'f' AND c1.relnamespace = c2.relnamespace AND
    pg_catalog.pg_table_is_visible(c1.oid);
--> user_id|users|id|c

--- Django: constraints
SELECT c.conname, array( SELECT attname FROM unnest(c.conkey) WITH ORDINALITY cols(colid, arridx)
    JOIN pg_attribute AS ca ON cols.colid = ca.attnum WHERE ca.attrelid = c.conrelid ORDER BY
    cols.arridx ), c.contype,
 (SELECT fkc.relname || '.' || fka.attname FROM pg_attribute AS fka JOIN pg_class AS fkc ON
    fka.attrelid = fkc.oid WHERE fka.attrelid = c.confrelid AND fka.attnum = c.confkey[1]),
    cl.reloptions
FROM pg_constraint AS c JOIN pg_class AS cl ON c.conrelid = cl.oid WHERE cl.relname = 'posts' AND
    pg_catalog.pg_table_is_visible(cl.oid) ORDER BY 1;
--> posts_pkey|{id}|p|NULL|NULL
--> posts_user_id_fkey|{user_id}|f|users.id|NULL

--- Django: indexes
SELECT indexname, array_agg(attname ORDER BY arridx), indisunique, indisprimary, array_agg(ordering
    ORDER BY arridx), amname, exprdef, s2.attoptions
FROM ( SELECT c2.relname as indexname, idx.*, attr.attname, am.amname, CASE WHEN idx.indexprs IS
    NOT NULL THEN pg_get_indexdef(idx.indexrelid) END AS exprdef,
 CASE am.amname WHEN 'btree' THEN CASE (option & 1) WHEN 1 THEN 'DESC' ELSE 'ASC' END END as
    ordering, c2.reloptions as attoptions
 FROM ( SELECT * FROM pg_index i, unnest(i.indkey, i.indoption) WITH ORDINALITY koi(key, option,
    arridx) ) idx
 LEFT JOIN pg_class c ON idx.indrelid = c.oid LEFT JOIN pg_class c2 ON idx.indexrelid = c2.oid LEFT
    JOIN pg_am am ON c2.relam = am.oid
 LEFT JOIN pg_attribute attr ON attr.attrelid = c.oid AND attr.attnum = idx.key WHERE c.relname =
    'posts' AND pg_catalog.pg_table_is_visible(c.oid) ) s2
GROUP BY indexname, indisunique, indisprimary, amname, exprdef, attoptions ORDER BY 1;
--> posts_incl|{title,len}|t|f|{ASC,ASC}|btree|NULL|NULL
--> posts_pkey|{id}|t|t|{ASC}|btree|NULL|NULL
--> posts_user|{user_id,title}|f|f|{ASC,ASC}|btree|NULL|NULL

--- Rails: tables
SELECT c.relname FROM pg_class c LEFT JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname
    = ANY (current_schemas(false)) AND c.relkind IN ('r','p') ORDER BY 1;
--> posts
--> tags
--> users

--- Rails: columns
SELECT a.attname, format_type(a.atttypid, a.atttypmod), pg_get_expr(d.adbin, d.adrelid),
    a.attnotnull, a.atttypid, a.atttypmod, c.collname, col_description(a.attrelid, a.attnum) AS
    comment, attidentity AS identity, attgenerated as attgenerated
FROM pg_attribute a LEFT JOIN pg_attrdef d ON a.attrelid = d.adrelid AND a.attnum = d.adnum LEFT
    JOIN pg_type t ON a.atttypid = t.oid LEFT JOIN pg_collation c ON a.attcollation = c.oid AND
    a.attcollation <> t.typcollation
WHERE a.attrelid = '"posts"'::regclass AND a.attnum > 0 AND NOT a.attisdropped ORDER BY a.attnum;
--> id|bigint|NULL|t|20|-1|NULL|NULL|a|
--> user_id|integer|NULL|f|23|-1|NULL|NULL||
--> title|text|NULL|f|25|-1|NULL|NULL||
--> len|integer|length(title)|f|23|-1|NULL|NULL||s

--- Rails: primary keys
SELECT a.attname FROM ( SELECT indrelid, indkey, generate_subscripts(indkey, 1) idx FROM pg_index
    WHERE indrelid = '"tags"'::regclass AND indisprimary ) i JOIN pg_attribute a ON a.attrelid =
    i.indrelid AND a.attnum = i.indkey[i.idx] ORDER BY i.idx;
--> a
--> b

--- Rails: types
SELECT t.oid, t.typname, t.typelem, t.typdelim, t.typinput, r.rngsubtype, t.typtype, t.typbasetype
    FROM pg_type as t LEFT JOIN pg_range as r ON oid = rngtypid WHERE t.typname IN ('int2', 'int4',
    'int8', 'oid', 'float4', 'float8', 'numeric', 'bool', 'timestamp', 'timestamptz', 'date',
    'text', 'varchar', 'bpchar', 'uuid', 'jsonb', 'bytea', 'time') ORDER BY t.oid;
--> 16|bool|0|,|boolin|NULL|b|0
--> 17|bytea|0|,|byteain|NULL|b|0
--> 20|int8|0|,|int8in|NULL|b|0
--> 21|int2|0|,|int2in|NULL|b|0
--> 23|int4|0|,|int4in|NULL|b|0
--> 25|text|0|,|textin|NULL|b|0
--> 26|oid|0|,|oidin|NULL|b|0
--> 700|float4|0|,|float4in|NULL|b|0
--> 701|float8|0|,|float8in|NULL|b|0
--> 1042|bpchar|0|,|bpcharin|NULL|b|0
--> 1043|varchar|0|,|varcharin|NULL|b|0
--> 1082|date|0|,|date_in|NULL|b|0
--> 1083|time|0|,|time_in|NULL|b|0
--> 1114|timestamp|0|,|timestamp_in|NULL|b|0
--> 1184|timestamptz|0|,|timestamptz_in|NULL|b|0
--> 1700|numeric|0|,|numeric_in|NULL|b|0
--> 2950|uuid|0|,|uuid_in|NULL|b|0
--> 3802|jsonb|0|,|jsonb_in|NULL|b|0

--- Rails: types 2
SELECT t.typname, t.typelem <> 0, t.typdelim, t.typinput, t.typtype FROM pg_type as t LEFT JOIN
    pg_range as r ON oid = rngtypid WHERE t.typtype IN ('r', 'e', 'd') OR t.typinput::varchar =
    'array_in' OR t.typelem != 0 AND t.typname IN ('_mood', '_int4', '_text') ORDER BY t.typname
    LIMIT 0;

--- Rails: indexes
SELECT distinct i.relname, d.indisunique, d.indkey, pg_get_indexdef(d.indexrelid),
    pg_catalog.obj_description(i.oid, 'pg_class') AS comment, d.indisvalid, ARRAY( SELECT
    pg_get_indexdef(d.indexrelid, k + 1, true) FROM generate_subscripts(d.indkey, 1) AS k ORDER BY
    k ) AS columns
FROM pg_class t INNER JOIN pg_index d ON t.oid = d.indrelid INNER JOIN pg_class i ON d.indexrelid =
    i.oid LEFT JOIN pg_namespace n ON n.oid = t.relnamespace
WHERE i.relkind IN ('i', 'I') AND d.indisprimary = 'f' AND t.relname = 'posts' AND n.nspname = ANY
    (current_schemas(false)) ORDER BY i.relname;
--> posts_incl|t|3 4|CREATE UNIQUE INDEX posts_incl ON public.posts USING btree (title) INCLUDE (len)|NULL|t|{title,len}
--> posts_user|f|2 3|CREATE INDEX posts_user ON public.posts USING btree (user_id, title)|NULL|t|{user_id,title}

--- Rails: foreign keys
SELECT t2.oid::regclass::text AS to_table, a1.attname AS column, a2.attname AS primary_key,
    c.conname AS name, c.confupdtype AS on_update, c.confdeltype AS on_delete, c.convalidated AS
    valid, c.condeferrable AS deferrable, c.condeferred AS deferred, array_length(c.conkey, 1), (
    SELECT array_agg(a.attname ORDER BY idx) FROM ( SELECT idx, c.conkey[idx] AS conkey_elem FROM
    generate_subscripts(c.conkey, 1) AS idx ) indexed_conkeys JOIN pg_attribute a ON a.attrelid =
    t1.oid AND a.attnum = indexed_conkeys.conkey_elem ) AS conkey_names
FROM pg_constraint c JOIN pg_class t1 ON c.conrelid = t1.oid JOIN pg_class t2 ON c.confrelid =
    t2.oid JOIN pg_attribute a1 ON a1.attnum = c.conkey[1] AND a1.attrelid = t1.oid JOIN
    pg_attribute a2 ON a2.attnum = c.confkey[1] AND a2.attrelid = t2.oid JOIN pg_namespace t3 ON
    c.connamespace = t3.oid
WHERE c.contype = 'f' AND t1.relname = 'posts' AND t3.nspname = ANY (current_schemas(false)) ORDER
    BY c.conname;
--> users|user_id|id|posts_user_id_fkey|a|c|t|f|f|1|{user_id}

--- Rails: check constraints
SELECT conname, pg_get_constraintdef(c.oid, true) AS constraintdef, c.convalidated AS valid FROM
    pg_constraint c JOIN pg_class t ON c.conrelid = t.oid JOIN pg_namespace n ON n.oid =
    c.connamespace WHERE c.contype = 'c' AND t.relname = 'users' AND n.nspname = ANY
    (current_schemas(false));
--> users_n_check|CHECK (n > 0.5)|t

--- Rails: enums 2
SELECT type.typname AS name, n.nspname AS schema, array_agg(enum.enumlabel ORDER BY
    enum.enumsortorder) AS value FROM pg_enum AS enum JOIN pg_type AS type ON (type.oid =
    enum.enumtypid) JOIN pg_namespace n ON type.typnamespace = n.oid WHERE n.nspname = ANY
    (current_schemas(false)) GROUP BY type.OID, n.nspname, type.typname;
--> mood|public|{sad,ok}

--- Rails: serial
SELECT attr.attname, nsp.nspname, seq.relname FROM pg_class seq, pg_attribute attr, pg_depend dep,
    pg_constraint cons, pg_namespace nsp WHERE seq.oid = dep.objid AND seq.relkind = 'S' AND
    attr.attrelid = dep.refobjid AND attr.attnum = dep.refobjsubid AND attr.attrelid =
    cons.conrelid AND attr.attnum = cons.conkey[1] AND seq.relnamespace = nsp.oid AND cons.contype
    = 'p' AND dep.classid = 'pg_class'::regclass AND dep.refobjid = '"users"'::regclass;
--> id|public|users_id_seq

--- SQLAlchemy: has table
SELECT pg_catalog.pg_class.relname FROM pg_catalog.pg_class JOIN pg_catalog.pg_namespace ON
    pg_catalog.pg_namespace.oid = pg_catalog.pg_class.relnamespace WHERE
    pg_catalog.pg_class.relname = 'users' AND pg_catalog.pg_class.relkind = ANY (ARRAY['r', 'p',
    'f', 'v', 'm']) AND pg_catalog.pg_table_is_visible(pg_catalog.pg_class.oid) AND
    pg_catalog.pg_namespace.nspname != 'pg_catalog';
--> users

--- SQLAlchemy: columns
SELECT pg_catalog.pg_attribute.attname AS name,
    pg_catalog.format_type(pg_catalog.pg_attribute.atttypid, pg_catalog.pg_attribute.atttypmod) AS
    format_type, (SELECT pg_catalog.pg_get_expr(pg_catalog.pg_attrdef.adbin,
    pg_catalog.pg_attrdef.adrelid) AS pg_get_expr_1 FROM pg_catalog.pg_attrdef WHERE
    pg_catalog.pg_attrdef.adrelid = pg_catalog.pg_attribute.attrelid AND
    pg_catalog.pg_attrdef.adnum = pg_catalog.pg_attribute.attnum AND
    pg_catalog.pg_attribute.atthasdef) AS "default", pg_catalog.pg_attribute.attnotnull AS
    not_null, pg_catalog.pg_class.relname AS table_name, pg_catalog.pg_description.description AS
    comment, pg_catalog.pg_attribute.attgenerated AS generated,
(SELECT json_build_object('always', pg_catalog.pg_attribute.attidentity = 'a', 'start',
    pg_catalog.pg_sequence.seqstart, 'increment', pg_catalog.pg_sequence.seqincrement, 'minvalue',
    pg_catalog.pg_sequence.seqmin, 'maxvalue', pg_catalog.pg_sequence.seqmax, 'cache',
    pg_catalog.pg_sequence.seqcache, 'cycle', pg_catalog.pg_sequence.seqcycle) AS
    json_build_object_1 FROM pg_catalog.pg_sequence WHERE pg_catalog.pg_attribute.attidentity != ''
    AND pg_catalog.pg_sequence.seqrelid =
    CAST(CAST(pg_catalog.pg_get_serial_sequence(CAST(CAST(pg_catalog.pg_attribute.attrelid AS
    REGCLASS) AS TEXT), pg_catalog.pg_attribute.attname) AS REGCLASS) AS OID)) AS identity_options
FROM pg_catalog.pg_class LEFT OUTER JOIN pg_catalog.pg_attribute ON pg_catalog.pg_class.oid =
    pg_catalog.pg_attribute.attrelid AND pg_catalog.pg_attribute.attnum > 0 AND NOT
    pg_catalog.pg_attribute.attisdropped LEFT OUTER JOIN pg_catalog.pg_description ON
    pg_catalog.pg_description.objoid = pg_catalog.pg_attribute.attrelid AND
    pg_catalog.pg_description.objsubid = pg_catalog.pg_attribute.attnum JOIN
    pg_catalog.pg_namespace ON pg_catalog.pg_namespace.oid = pg_catalog.pg_class.relnamespace
WHERE pg_catalog.pg_class.relkind = ANY (ARRAY['r', 'p', 'f', 'v', 'm']) AND
    pg_catalog.pg_table_is_visible(pg_catalog.pg_class.oid) AND pg_catalog.pg_namespace.nspname !=
    'pg_catalog' AND pg_catalog.pg_class.relname IN ('users', 'posts') ORDER BY
    pg_catalog.pg_class.relname, pg_catalog.pg_attribute.attnum;
--> id|bigint|NULL|t|posts|NULL||{"always" : true, "start" : 1, "increment" : 1, "minvalue" : 1, "maxvalue" : 9223372036854775807, "cache" : 1, "cycle" : false}
--> user_id|integer|NULL|f|posts|NULL||NULL
--> title|text|NULL|f|posts|NULL||NULL
--> len|integer|length(title)|f|posts|NULL|s|NULL
--> id|integer|nextval('users_id_seq'::regclass)|t|users|NULL||NULL
--> email|character varying(100)|NULL|t|users|where to write||NULL
--> m|mood|'ok'::mood|f|users|NULL||NULL
--> n|numeric(10,2)|NULL|f|users|NULL||NULL
--> tags|text[]|NULL|f|users|NULL||NULL
--> at|timestamp with time zone|now()|f|users|NULL||NULL
--> c|character(3)|NULL|f|users|NULL||NULL
--> r|real|NULL|f|users|NULL||NULL
--> s|smallint|3|f|users|NULL||NULL
--> j|jsonb|'{}'::jsonb|f|users|NULL||NULL
--> b|boolean|false|f|users|NULL||NULL
--> d|date|NULL|f|users|NULL||NULL
--> Odd name|text|'x'::text|f|users|NULL||NULL
--> u|uuid|NULL|f|users|NULL||NULL
--> ts|timestamp(3) without time zone|NULL|f|users|NULL||NULL
--> f|double precision|NULL|f|users|NULL||NULL
--> by|bytea|NULL|f|users|NULL||NULL

--- SQLAlchemy: constraints
SELECT attr.conrelid::regclass, array_agg(CAST(attr.attname AS TEXT) ORDER BY attr.ord) AS cols,
    attr.conname, min(attr.description) AS description, NULL AS extra FROM (SELECT con.conrelid AS
    conrelid, con.conname AS conname, con.conindid AS conindid, con.description AS description,
    con.ord AS ord, pg_catalog.pg_attribute.attname AS attname FROM pg_catalog.pg_attribute JOIN
    (SELECT pg_catalog.pg_constraint.conrelid AS conrelid, pg_catalog.pg_constraint.conname AS
    conname, pg_catalog.pg_constraint.conindid AS conindid, unnest(pg_catalog.pg_constraint.conkey)
    AS attnum, generate_subscripts(pg_catalog.pg_constraint.conkey, 1) AS ord,
    pg_catalog.pg_description.description AS description FROM pg_catalog.pg_constraint LEFT OUTER
    JOIN pg_catalog.pg_description ON pg_catalog.pg_description.objoid =
    pg_catalog.pg_constraint.oid WHERE pg_catalog.pg_constraint.contype = 'p' AND
    pg_catalog.pg_constraint.conrelid IN ('tags'::regclass)) AS con ON
    pg_catalog.pg_attribute.attnum = con.attnum AND pg_catalog.pg_attribute.attrelid = con.conrelid
    WHERE con.conrelid IN ('tags'::regclass)) AS attr GROUP BY attr.conrelid, attr.conname ORDER BY
    attr.conrelid, attr.conname;
--> tags|{a,b}|tags_pkey|NULL|NULL

--- SQLAlchemy: foreign keys
SELECT pg_catalog.pg_class.relname, pg_catalog.pg_constraint.conname, CASE WHEN
    (pg_catalog.pg_constraint.oid IS NOT NULL) THEN
    pg_catalog.pg_get_constraintdef(pg_catalog.pg_constraint.oid, true) END AS anon_1,
    nsp_ref.nspname, pg_catalog.pg_description.description FROM pg_catalog.pg_class LEFT OUTER JOIN
    pg_catalog.pg_constraint ON pg_catalog.pg_class.oid = pg_catalog.pg_constraint.conrelid AND
    pg_catalog.pg_constraint.contype = 'f' LEFT OUTER JOIN pg_catalog.pg_class AS cls_ref ON
    cls_ref.oid = pg_catalog.pg_constraint.confrelid LEFT OUTER JOIN pg_catalog.pg_namespace AS
    nsp_ref ON cls_ref.relnamespace = nsp_ref.oid LEFT OUTER JOIN pg_catalog.pg_description ON
    pg_catalog.pg_description.objoid = pg_catalog.pg_constraint.oid JOIN pg_catalog.pg_namespace ON
    pg_catalog.pg_namespace.oid = pg_catalog.pg_class.relnamespace WHERE
    pg_catalog.pg_class.relkind = ANY (ARRAY['r', 'p', 'f']) AND
    pg_catalog.pg_table_is_visible(pg_catalog.pg_class.oid) AND pg_catalog.pg_namespace.nspname !=
    'pg_catalog' AND pg_catalog.pg_class.relname IN ('posts', 'tags') ORDER BY
    pg_catalog.pg_class.relname, pg_catalog.pg_constraint.conname;
--> posts|posts_user_id_fkey|FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE|public|NULL
--> tags|fk2|FOREIGN KEY (a) REFERENCES posts(id) ON UPDATE CASCADE ON DELETE SET NULL DEFERRABLE INITIALLY DEFERRED|public|NULL

--- SQLAlchemy: indexes
SELECT cls_idx.relname AS relname_index, pg_catalog.pg_index.indisunique,
    pg_catalog.pg_constraint.conrelid IS NOT NULL AS has_constraint, pg_catalog.pg_index.indoption,
    cls_idx.reloptions, pg_catalog.pg_am.amname, CASE WHEN (pg_catalog.pg_index.indpred IS NOT
    NULL) THEN pg_catalog.pg_get_expr(pg_catalog.pg_index.indpred, pg_catalog.pg_index.indrelid)
    END AS filter_definition, pg_catalog.pg_index.indnkeyatts, idx_cols.elements
FROM pg_catalog.pg_index JOIN (SELECT idx_attr.indexrelid AS indexrelid, idx_attr.indrelid AS
    indrelid, min(idx_attr.indnkeyatts) AS n, array_agg(idx_attr.element ORDER BY idx_attr.ord) AS
    elements FROM (SELECT idx.indexrelid AS indexrelid, idx.indrelid AS indrelid, idx.ord AS ord,
    idx.indnkeyatts AS indnkeyatts, CASE WHEN (idx.attnum = 0) THEN
    pg_catalog.pg_get_indexdef(idx.indexrelid, idx.ord + 1, true) ELSE
    CAST(pg_catalog.pg_attribute.attname AS TEXT) END AS element, idx.attnum = 0 AS is_expr FROM
    (SELECT pg_catalog.pg_index.indexrelid AS indexrelid, pg_catalog.pg_index.indrelid AS indrelid,
    unnest(pg_catalog.pg_index.indkey) AS attnum, unnest(pg_catalog.pg_index.indclass) AS
    att_opclass, generate_subscripts(pg_catalog.pg_index.indkey, 1) AS ord,
    pg_catalog.pg_index.indnkeyatts AS indnkeyatts FROM pg_catalog.pg_index WHERE NOT
    pg_catalog.pg_index.indisprimary) AS idx LEFT OUTER JOIN pg_catalog.pg_attribute ON
    pg_catalog.pg_attribute.attnum = idx.attnum AND pg_catalog.pg_attribute.attrelid =
    idx.indrelid) AS idx_attr GROUP BY idx_attr.indexrelid, idx_attr.indrelid) AS idx_cols ON
    pg_catalog.pg_index.indexrelid = idx_cols.indexrelid JOIN pg_catalog.pg_class AS cls_idx ON
    pg_catalog.pg_index.indexrelid = cls_idx.oid JOIN pg_catalog.pg_am ON cls_idx.relam =
    pg_catalog.pg_am.oid LEFT OUTER JOIN pg_catalog.pg_constraint ON pg_catalog.pg_index.indrelid =
    pg_catalog.pg_constraint.conrelid AND pg_catalog.pg_index.indexrelid =
    pg_catalog.pg_constraint.conindid AND pg_catalog.pg_constraint.contype = ANY (ARRAY['p', 'u',
    'x'])
WHERE pg_catalog.pg_index.indrelid IN ('posts'::regclass, 'users'::regclass) AND NOT
    pg_catalog.pg_index.indisprimary ORDER BY cls_idx.relname;
--> posts_incl|t|f|0|NULL|btree|NULL|1|{title,len}
--> posts_user|f|f|0 0|NULL|btree|NULL|2|{user_id,title}
--> users_email_key|t|t|0|NULL|btree|NULL|1|{email}

--- SQLAlchemy: domains and enums
SELECT pg_catalog.pg_type.typname AS name, pg_catalog.pg_type_is_visible(pg_catalog.pg_type.oid) AS
    visible, pg_catalog.pg_namespace.nspname AS schema, lbl_agg.labels AS labels FROM
    pg_catalog.pg_type JOIN pg_catalog.pg_namespace ON pg_catalog.pg_namespace.oid =
    pg_catalog.pg_type.typnamespace LEFT OUTER JOIN (SELECT pg_catalog.pg_enum.enumtypid AS
    enumtypid, array_agg(CAST(pg_catalog.pg_enum.enumlabel AS TEXT) ORDER BY
    pg_catalog.pg_enum.enumsortorder) AS labels FROM pg_catalog.pg_enum GROUP BY
    pg_catalog.pg_enum.enumtypid) AS lbl_agg ON pg_catalog.pg_type.oid = lbl_agg.enumtypid WHERE
    pg_catalog.pg_type.typtype = 'e' ORDER BY pg_catalog.pg_namespace.nspname,
    pg_catalog.pg_type.typname;
--> mood|t|public|{sad,ok}

--- asyncpg: types
WITH RECURSIVE typeinfo_tree( oid, ns, name, kind, basetype, elemtype, elemdelim, range_subtype,
    attrtypoids, attrnames, depth) AS ( SELECT ti.oid, ti.ns, ti.name, ti.kind, ti.basetype,
    ti.elemtype, ti.elemdelim, ti.range_subtype, ti.attrtypoids, ti.attrnames, 0 FROM (SELECT t.oid
    AS oid, ns.nspname AS ns, t.typname AS name, t.typtype AS kind,
 (CASE WHEN t.typtype = 'd' THEN (WITH RECURSIVE typebases(oid, depth) AS (SELECT t2.typbasetype AS
    oid, 0 AS depth FROM pg_type t2 WHERE t2.oid = t.oid UNION ALL SELECT t2.typbasetype AS oid,
    tb.depth + 1 AS depth FROM pg_type t2, typebases tb WHERE tb.oid = t2.oid AND t2.typbasetype !=
    0) SELECT oid FROM typebases ORDER BY depth DESC LIMIT 1) ELSE NULL END) AS basetype,
 t.typelem AS elemtype, elem_t.typdelim AS elemdelim, range_t.rngsubtype AS range_subtype,
 (CASE WHEN t.typtype = 'c' THEN (SELECT array_agg(ia.atttypid ORDER BY ia.attnum) FROM
    pg_attribute ia INNER JOIN pg_class c ON (ia.attrelid = c.oid) WHERE ia.attnum > 0 AND NOT
    ia.attisdropped AND c.reltype = t.oid) ELSE NULL END) AS attrtypoids,
 (CASE WHEN t.typtype = 'c' THEN (SELECT array_agg(ia.attname::text ORDER BY ia.attnum) FROM
    pg_attribute ia INNER JOIN pg_class c ON (ia.attrelid = c.oid) WHERE ia.attnum > 0 AND NOT
    ia.attisdropped AND c.reltype = t.oid) ELSE NULL END) AS attrnames
FROM pg_catalog.pg_type AS t INNER JOIN pg_catalog.pg_namespace ns ON (ns.oid = t.typnamespace)
LEFT JOIN pg_type elem_t ON (t.typlen = -1 AND t.typelem != 0 AND t.typelem = elem_t.oid)
LEFT JOIN pg_range range_t ON (t.oid = range_t.rngtypid))
 AS ti WHERE ti.oid = any(ARRAY['mood'::regtype, 'mood[]'::regtype]::oid[]) UNION ALL SELECT
    ti.oid, ti.ns, ti.name, ti.kind, ti.basetype, ti.elemtype, ti.elemdelim, ti.range_subtype,
    ti.attrtypoids, ti.attrnames, tt.depth + 1 FROM (SELECT t.oid AS oid, ns.nspname AS ns,
    t.typname AS name, t.typtype AS kind,
 (CASE WHEN t.typtype = 'd' THEN (WITH RECURSIVE typebases(oid, depth) AS (SELECT t2.typbasetype AS
    oid, 0 AS depth FROM pg_type t2 WHERE t2.oid = t.oid UNION ALL SELECT t2.typbasetype AS oid,
    tb.depth + 1 AS depth FROM pg_type t2, typebases tb WHERE tb.oid = t2.oid AND t2.typbasetype !=
    0) SELECT oid FROM typebases ORDER BY depth DESC LIMIT 1) ELSE NULL END) AS basetype,
 t.typelem AS elemtype, elem_t.typdelim AS elemdelim, range_t.rngsubtype AS range_subtype,
 (CASE WHEN t.typtype = 'c' THEN (SELECT array_agg(ia.atttypid ORDER BY ia.attnum) FROM
    pg_attribute ia INNER JOIN pg_class c ON (ia.attrelid = c.oid) WHERE ia.attnum > 0 AND NOT
    ia.attisdropped AND c.reltype = t.oid) ELSE NULL END) AS attrtypoids,
 (CASE WHEN t.typtype = 'c' THEN (SELECT array_agg(ia.attname::text ORDER BY ia.attnum) FROM
    pg_attribute ia INNER JOIN pg_class c ON (ia.attrelid = c.oid) WHERE ia.attnum > 0 AND NOT
    ia.attisdropped AND c.reltype = t.oid) ELSE NULL END) AS attrnames
FROM pg_catalog.pg_type AS t INNER JOIN pg_catalog.pg_namespace ns ON (ns.oid = t.typnamespace)
LEFT JOIN pg_type elem_t ON (t.typlen = -1 AND t.typelem != 0 AND t.typelem = elem_t.oid)
LEFT JOIN pg_range range_t ON (t.oid = range_t.rngtypid))
 ti, typeinfo_tree tt WHERE (tt.elemtype IS NOT NULL AND ti.oid = tt.elemtype) OR (tt.attrtypoids
    IS NOT NULL AND ti.oid = any(tt.attrtypoids)) OR (tt.range_subtype IS NOT NULL AND ti.oid =
    tt.range_subtype) OR (tt.basetype IS NOT NULL AND ti.oid = tt.basetype) )
SELECT DISTINCT name, ns, kind, elemdelim, attrnames, depth, basetype::regtype::text AS
    basetype_name, elemtype::regtype::text AS elemtype_name, range_subtype::regtype::text AS
    range_subtype_name FROM typeinfo_tree ORDER BY depth DESC, name;
--> mood|public|e|NULL|NULL|1|NULL|-|NULL
--> _mood|public|b|,|NULL|0|NULL|mood|NULL
--> mood|public|e|NULL|NULL|0|NULL|-|NULL

--- Npgsql: types
SELECT ns.nspname, t.typname, t.typtype, t.typnotnull, t.elemtypoid IS NULL FROM ( SELECT typ.oid,
    typ.typnamespace, typ.typname, typ.typtype, typ.typrelid, typ.typnotnull, typ.relkind,
    elemtyp.oid AS elemtypoid, elemtyp.typname AS elemtypname, elemcls.relkind AS elemrelkind, CASE
    WHEN elemproc.proname='array_recv' THEN 'a' ELSE elemtyp.typtype END AS elemtyptype FROM (
    SELECT typ.oid, typnamespace, typname, typrelid, typnotnull, relkind, typelem AS elemoid, CASE
    WHEN proc.proname='array_recv' THEN 'a' ELSE typ.typtype END AS typtype, CASE WHEN
    proc.proname='array_recv' THEN typ.typelem WHEN typ.typtype='r' THEN rngsubtype WHEN
    typ.typtype='m' THEN (SELECT rngtypid FROM pg_range WHERE rngmultitypid = typ.oid) WHEN
    typ.typtype='d' THEN typ.typbasetype END AS elemtypoid FROM pg_type AS typ LEFT JOIN pg_class
    AS cls ON (cls.oid = typ.typrelid) LEFT JOIN pg_proc AS proc ON proc.oid = typ.typreceive LEFT
    JOIN pg_range ON (pg_range.rngtypid = typ.oid) ) AS typ LEFT JOIN pg_type AS elemtyp ON
    elemtyp.oid = elemtypoid LEFT JOIN pg_class AS elemcls ON (elemcls.oid = elemtyp.typrelid) LEFT
    JOIN pg_proc AS elemproc ON elemproc.oid = elemtyp.typreceive ) AS t JOIN pg_namespace AS ns ON
    (ns.oid = typnamespace) WHERE (typtype IN ('b', 'r', 'm', 'e', 'd') OR (typtype = 'c' AND
    relkind='c') OR (typtype = 'p' AND typname IN ('record', 'void', 'unknown')) OR (typtype = 'a'
    AND ( elemtyptype IN ('b', 'r', 'm', 'e', 'd') OR (elemtyptype = 'p' AND elemtypname IN
    ('record', 'void')) OR (elemtyptype = 'c' AND elemrelkind='c') ))) AND typname IN ('int4',
    '_int4', 'text', '_text', 'mood', '_mood', 'bool', 'users') ORDER BY typname;
--> pg_catalog|_int4|a|f|f
--> public|_mood|a|f|f
--> pg_catalog|_text|a|f|f
--> pg_catalog|bool|b|f|t
--> pg_catalog|int4|b|f|t
--> public|mood|e|f|t
--> pg_catalog|text|b|f|t

--- JDBC: tables
SELECT NULL AS TABLE_CAT, n.nspname AS TABLE_SCHEM, c.relname AS TABLE_NAME, CASE n.nspname ~
    '^pg_' OR n.nspname = 'information_schema' WHEN true THEN CASE WHEN n.nspname = 'pg_catalog' OR
    n.nspname = 'information_schema' THEN CASE c.relkind WHEN 'r' THEN 'SYSTEM TABLE' WHEN 'v' THEN
    'SYSTEM VIEW' WHEN 'i' THEN 'SYSTEM INDEX' ELSE NULL END ELSE NULL END WHEN false THEN CASE
    c.relkind WHEN 'r' THEN 'TABLE' WHEN 'p' THEN 'PARTITIONED TABLE' WHEN 'i' THEN 'INDEX' WHEN
    'S' THEN 'SEQUENCE' WHEN 'v' THEN 'VIEW' ELSE NULL END ELSE NULL END AS TABLE_TYPE,
    d.description AS REMARKS, '' as TYPE_CAT, '' as TYPE_SCHEM, '' as TYPE_NAME, '' AS
    SELF_REFERENCING_COL_NAME, '' AS REF_GENERATION FROM pg_catalog.pg_namespace n,
    pg_catalog.pg_class c LEFT JOIN pg_catalog.pg_description d ON (c.oid = d.objoid AND d.objsubid
    = 0 and d.classoid = 'pg_class'::regclass) WHERE c.relnamespace = n.oid AND n.nspname LIKE
    'public' AND (false OR ( c.relkind = 'r' AND n.nspname !~ '^pg_' AND n.nspname <>
    'information_schema' ) ) ORDER BY TABLE_TYPE,TABLE_SCHEM,TABLE_NAME;
--> NULL|public|posts|TABLE|NULL|||||
--> NULL|public|tags|TABLE|NULL|||||
--> NULL|public|users|TABLE|people|||||

--- JDBC: columns
SELECT * FROM (SELECT n.nspname,c.relname,a.attname,a.atttypid = 23 AS is_int,a.attnotnull OR
    (t.typtype = 'd' AND t.typnotnull) AS attnotnull,a.atttypmod,a.attlen,t.typtypmod,row_number()
    OVER (PARTITION BY a.attrelid ORDER BY a.attnum) AS attnum, nullif(a.attidentity, '') as
    attidentity,nullif(a.attgenerated, '') as attgenerated,pg_catalog.pg_get_expr(def.adbin,
    def.adrelid) AS adsrc,dsc.description,t.typbasetype,t.typtype FROM pg_catalog.pg_namespace n
    JOIN pg_catalog.pg_class c ON (c.relnamespace = n.oid) JOIN pg_catalog.pg_attribute a ON
    (a.attrelid=c.oid) JOIN pg_catalog.pg_type t ON (a.atttypid = t.oid) LEFT JOIN
    pg_catalog.pg_attrdef def ON (a.attrelid=def.adrelid AND a.attnum = def.adnum) LEFT JOIN
    pg_catalog.pg_description dsc ON (c.oid=dsc.objoid AND a.attnum = dsc.objsubid) LEFT JOIN
    pg_catalog.pg_class dc ON (dc.oid=dsc.classoid AND dc.relname='pg_class') LEFT JOIN
    pg_catalog.pg_namespace dn ON (dc.relnamespace=dn.oid AND dn.nspname='pg_catalog') WHERE
    c.relkind in ('r','p','v','f','m') and a.attnum > 0 AND NOT a.attisdropped AND n.nspname LIKE
    'public' AND c.relname LIKE 'users') c WHERE true ORDER BY nspname,c.relname,attnum;
--> public|users|id|t|t|-1|4|-1|1|NULL|NULL|nextval('users_id_seq'::regclass)|NULL|0|b
--> public|users|email|f|t|104|-1|-1|2|NULL|NULL|NULL|where to write|0|b
--> public|users|m|f|f|-1|4|-1|3|NULL|NULL|'ok'::mood|NULL|0|e
--> public|users|n|f|f|655366|-1|-1|4|NULL|NULL|NULL|NULL|0|b
--> public|users|tags|f|f|-1|-1|-1|5|NULL|NULL|NULL|NULL|0|b
--> public|users|at|f|f|-1|8|-1|6|NULL|NULL|now()|NULL|0|b
--> public|users|c|f|f|7|-1|-1|7|NULL|NULL|NULL|NULL|0|b
--> public|users|r|f|f|-1|4|-1|8|NULL|NULL|NULL|NULL|0|b
--> public|users|s|f|f|-1|2|-1|9|NULL|NULL|3|NULL|0|b
--> public|users|j|f|f|-1|-1|-1|10|NULL|NULL|'{}'::jsonb|NULL|0|b
--> public|users|b|f|f|-1|1|-1|11|NULL|NULL|false|NULL|0|b
--> public|users|d|f|f|-1|4|-1|12|NULL|NULL|NULL|NULL|0|b
--> public|users|Odd name|f|f|-1|-1|-1|13|NULL|NULL|'x'::text|NULL|0|b
--> public|users|u|f|f|-1|16|-1|14|NULL|NULL|NULL|NULL|0|b
--> public|users|ts|f|f|3|8|-1|15|NULL|NULL|NULL|NULL|0|b
--> public|users|f|f|f|-1|8|-1|16|NULL|NULL|NULL|NULL|0|b
--> public|users|by|f|f|-1|-1|-1|17|NULL|NULL|NULL|NULL|0|b

--- JDBC: type by oid
SELECT n.nspname = ANY(current_schemas(true)), n.nspname, t.typname FROM pg_catalog.pg_type t JOIN
    pg_catalog.pg_namespace n ON t.typnamespace = n.oid WHERE t.oid = 1007;
--> t|pg_catalog|_int4

--- JDBC: type info
SELECT typinput='pg_catalog.array_in'::regproc as is_array, typtype, typname, pg_type.oid FROM
    pg_catalog.pg_type LEFT JOIN (select ns.oid as nspoid, ns.nspname, r.r from pg_namespace as ns
    join ( select s.r, (current_schemas(false))[s.r] as nspname from generate_series(1,
    array_upper(current_schemas(false), 1)) as s(r) ) as r using ( nspname ) ) as sp ON sp.nspoid =
    typnamespace WHERE typname = 'jsonb' ORDER BY sp.r, pg_type.oid DESC LIMIT 1;
--> f|b|jsonb|3802

--- TypeORM: version and schema
SELECT * FROM current_schema();
--> public

--- TypeORM: enums
SELECT "n"."nspname", "t"."typname" FROM "pg_type" "t" INNER JOIN "pg_namespace" "n" ON "n"."oid" =
    "t"."typnamespace" WHERE "n"."nspname" = 'public' AND "t"."typname" = 'mood';
--> public|mood

--- TypeORM: indices
SELECT "ns"."nspname" AS "table_schema", "t"."relname" AS "table_name", "i"."relname" AS
    "constraint_name", "a"."attname" AS "column_name", CASE "ix"."indisunique" WHEN 't' THEN 'TRUE'
    ELSE'FALSE' END AS "is_unique", pg_get_expr("ix"."indpred", "ix"."indrelid") AS "condition",
    "types"."typname" AS "type_name", "am"."amname" AS "index_type" FROM "pg_class" "t" INNER JOIN
    "pg_index" "ix" ON "ix"."indrelid" = "t"."oid" INNER JOIN "pg_attribute" "a" ON "a"."attrelid"
    = "t"."oid" AND "a"."attnum" = ANY ("ix"."indkey") INNER JOIN "pg_namespace" "ns" ON "ns"."oid"
    = "t"."relnamespace" INNER JOIN "pg_class" "i" ON "i"."oid" = "ix"."indexrelid" INNER JOIN
    "pg_type" "types" ON "types"."oid" = "a"."atttypid" INNER JOIN "pg_am" "am" ON "i"."relam" =
    "am"."oid" LEFT JOIN "pg_constraint" "cnst" ON "cnst"."conname" = "i"."relname" WHERE
    "t"."relkind" IN ('r', 'p') AND "cnst"."contype" IS NULL AND (("ns"."nspname" = 'public' AND
    "t"."relname" = 'posts')) ORDER BY 3, 4;
--> public|posts|posts_incl|len|TRUE|NULL|int4|btree
--> public|posts|posts_incl|title|TRUE|NULL|text|btree
--> public|posts|posts_user|title|FALSE|NULL|text|btree
--> public|posts|posts_user|user_id|FALSE|NULL|int4|btree

--- TypeORM: constraints
SELECT "ns"."nspname" AS "table_schema", "t"."relname" AS "table_name", "cnst"."conname" AS
    "constraint_name", pg_get_constraintdef("cnst"."oid") AS "expression", CASE "cnst"."contype"
    WHEN 'p' THEN 'PRIMARY' WHEN 'u' THEN 'UNIQUE' WHEN 'c' THEN 'CHECK' WHEN 'x' THEN 'EXCLUDE'
    END AS "constraint_type", "a"."attname" AS "column_name" FROM "pg_constraint" "cnst" INNER JOIN
    "pg_class" "t" ON "t"."oid" = "cnst"."conrelid" INNER JOIN "pg_namespace" "ns" ON "ns"."oid" =
    "cnst"."connamespace" LEFT JOIN "pg_attribute" "a" ON "a"."attrelid" = "cnst"."conrelid" AND
    "a"."attnum" = ANY ("cnst"."conkey") WHERE "t"."relkind" IN ('r', 'p') AND (("ns"."nspname" =
    'public' AND "t"."relname" = 'tags')) ORDER BY 3, 6;
--> public|tags|fk2|FOREIGN KEY (a) REFERENCES posts(id) ON UPDATE CASCADE ON DELETE SET NULL DEFERRABLE INITIALLY DEFERRED|NULL|a
--> public|tags|tags_pkey|PRIMARY KEY (a, b)|PRIMARY|a
--> public|tags|tags_pkey|PRIMARY KEY (a, b)|PRIMARY|b

--- TypeORM: foreign keys
SELECT "con"."conname" AS "constraint_name", "con"."nspname" AS "table_schema", "con"."relname" AS
    "table_name", "att2"."attname" AS "column_name", "ns"."nspname" AS "referenced_table_schema",
    "cl"."relname" AS "referenced_table_name", "att"."attname" AS "referenced_column_name",
    "con"."confdeltype" AS "on_delete", "con"."confupdtype" AS "on_update", "con"."condeferrable"
    AS "deferrable", "con"."condeferred" AS "deferred" FROM ( SELECT UNNEST ("con1"."conkey") AS
    "parent", UNNEST ("con1"."confkey") AS "child", "con1"."confrelid", "con1"."conrelid",
    "con1"."conname", "con1"."contype", "ns"."nspname", "cl"."relname", "con1"."condeferrable",
    CASE WHEN "con1"."condeferred" THEN 'INITIALLY DEFERRED' ELSE 'INITIALLY IMMEDIATE' END as
    condeferred, CASE "con1"."confdeltype" WHEN 'a' THEN 'NO ACTION' WHEN 'r' THEN 'RESTRICT' WHEN
    'c' THEN 'CASCADE' WHEN 'n' THEN 'SET NULL' WHEN 'd' THEN 'SET DEFAULT' END as "confdeltype",
    CASE "con1"."confupdtype" WHEN 'a' THEN 'NO ACTION' WHEN 'r' THEN 'RESTRICT' WHEN 'c' THEN
    'CASCADE' WHEN 'n' THEN 'SET NULL' WHEN 'd' THEN 'SET DEFAULT' END as "confupdtype" FROM
    "pg_class" "cl" INNER JOIN "pg_namespace" "ns" ON "cl"."relnamespace" = "ns"."oid" INNER JOIN
    "pg_constraint" "con1" ON "con1"."conrelid" = "cl"."oid" WHERE "con1"."contype" = 'f' AND
    (("ns"."nspname" = 'public' AND "cl"."relname" = 'posts')) ) "con" INNER JOIN "pg_attribute"
    "att" ON "att"."attrelid" = "con"."confrelid" AND "att"."attnum" = "con"."child" INNER JOIN
    "pg_class" "cl" ON "cl"."oid" = "con"."confrelid" AND "cl"."relispartition" = 'f' INNER JOIN
    "pg_namespace" "ns" ON "cl"."relnamespace" = "ns"."oid" INNER JOIN "pg_attribute" "att2" ON
    "att2"."attrelid" = "con"."conrelid" AND "att2"."attnum" = "con"."parent";
--> posts_user_id_fkey|public|posts|user_id|public|users|id|CASCADE|NO ACTION|f|INITIALLY IMMEDIATE

--- Sequelize: indexes
SELECT i.relname AS name, ix.indisprimary AS primary, ix.indisunique AS unique, ix.indkey AS
    indkey, array_agg(a.attnum ORDER BY a.attnum) as column_indexes, array_agg(a.attname ORDER BY
    a.attnum) AS column_names, pg_get_indexdef(ix.indexrelid) AS definition FROM pg_class t,
    pg_class i, pg_index ix, pg_attribute a WHERE t.oid = ix.indrelid AND i.oid = ix.indexrelid AND
    a.attrelid = t.oid AND t.relkind = 'r' and t.relname = 'users' AND a.attnum > 0 GROUP BY
    i.relname, ix.indexrelid, ix.indisprimary, ix.indisunique, ix.indkey ORDER BY i.relname;
--> users_email_key|f|t|2|{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17}|{id,email,m,n,tags,at,c,r,s,j,b,d,"Odd name",u,ts,f,by}|CREATE UNIQUE INDEX users_email_key ON public.users USING btree (email)
--> users_pkey|t|t|1|{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17}|{id,email,m,n,tags,at,c,r,s,j,b,d,"Odd name",u,ts,f,by}|CREATE UNIQUE INDEX users_pkey ON public.users USING btree (id)

--- Knex: and prisma locks
SELECT oid, typname FROM pg_type WHERE typname IN ('hstore', 'citext') OR typname = 'mood' AND false;

--- Prisma: columns
SELECT oid.namespace, info.table_name FROM (SELECT att.attname, cls.relname AS table_name FROM
    pg_attribute att JOIN pg_class cls ON cls.oid = att.attrelid WHERE cls.relname = 'tags' AND
    att.attnum > 0) info JOIN (SELECT ns.nspname AS namespace, cl.relname AS table_name FROM
    pg_class cl JOIN pg_namespace ns ON ns.oid = cl.relnamespace) oid ON oid.table_name =
    info.table_name;
--> public|tags
--> public|tags

--- Prisma: constraints
SELECT schemainfo.nspname AS schema_name, tableinfo.relname AS table_name, indexinfo.relname AS
    index_name, columninfo.attname AS column_name, rawindex.indisunique AS is_unique,
    rawindex.indisprimary AS is_primary_key, rawindex.indkeyidx AS column_index, opclass.opcname AS
    opclass, opclass.opcdefault AS opcdefault, indexaccess.amname AS index_algo, CASE
    rawindex.sort_order & 1 WHEN 1 THEN 'DESC' ELSE 'ASC' END AS column_order, CASE
    rawindex.sort_order & 2 WHEN 2 THEN true ELSE false END AS nulls_first, pc.condeferrable AS
    condeferrable, pc.condeferred AS condeferred FROM ( SELECT i.indrelid, i.indexrelid,
    i.indisunique, i.indisprimary, unnest(i.indkey) AS indkeyid, generate_subscripts(i.indkey, 1)
    AS indkeyidx, unnest(i.indclass) AS indclass, unnest(i.indoption) AS sort_order FROM pg_index i
    WHERE i.indpred IS NULL AND NOT i.indisexclusion ) rawindex INNER JOIN pg_class AS tableinfo ON
    tableinfo.oid = rawindex.indrelid INNER JOIN pg_class AS indexinfo ON indexinfo.oid =
    rawindex.indexrelid INNER JOIN pg_namespace AS schemainfo ON schemainfo.oid =
    tableinfo.relnamespace LEFT JOIN pg_attribute AS columninfo ON columninfo.attrelid =
    tableinfo.oid AND columninfo.attnum = rawindex.indkeyid INNER JOIN pg_am AS indexaccess ON
    indexaccess.oid = indexinfo.relam LEFT JOIN pg_opclass AS opclass ON opclass.oid =
    rawindex.indclass LEFT JOIN pg_constraint pc ON rawindex.indexrelid = pc.conindid AND
    pc.contype <> 'f' WHERE schemainfo.nspname = ANY ( ARRAY['public'] ) ORDER BY schema_name,
    table_name, index_name, column_index;
--> public|posts|posts_incl|title|t|f|0|text_ops|t|btree|ASC|f|NULL|NULL
--> public|posts|posts_incl|len|t|f|1|NULL|NULL|btree|ASC|f|NULL|NULL
--> public|posts|posts_pkey|id|t|t|0|int8_ops|t|btree|ASC|f|f|f
--> public|posts|posts_user|user_id|f|f|0|int4_ops|t|btree|ASC|f|NULL|NULL
--> public|posts|posts_user|title|f|f|1|text_ops|t|btree|ASC|f|NULL|NULL
--> public|tags|tags_pkey|a|t|t|0|int4_ops|t|btree|ASC|f|f|f
--> public|tags|tags_pkey|b|t|t|1|int4_ops|t|btree|ASC|f|f|f
--> public|users|users_email_key|email|t|f|0|text_ops|t|btree|ASC|f|f|f
--> public|users|users_pkey|id|t|t|0|int4_ops|t|btree|ASC|f|f|f

--- Drizzle: keys
SELECT nsp.nspname, cls.relname, attr.attname FROM pg_attribute attr JOIN pg_index idx ON
    idx.indrelid = attr.attrelid AND attr.attnum = ANY(idx.indkey) JOIN pg_class cls ON cls.oid =
    attr.attrelid JOIN pg_namespace nsp ON nsp.oid = cls.relnamespace WHERE idx.indisprimary AND
    nsp.nspname = 'public' ORDER BY 2, 3;
--> public|posts|id
--> public|tags|a
--> public|tags|b
--> public|users|id

--- psql: \d
SELECT n.nspname as "Schema",
  c.relname as "Name",
  CASE c.relkind WHEN 'r' THEN 'table' WHEN 'v' THEN 'view' WHEN 'm' THEN 'materialized view' WHEN
    'i' THEN 'index' WHEN 'S' THEN 'sequence' WHEN 't' THEN 'TOAST table' WHEN 'f' THEN
    'foreign table' WHEN 'p' THEN 'partitioned table' WHEN 'I' THEN 'partitioned index' END as
    "Type",
  pg_catalog.pg_get_userbyid(c.relowner) as "Owner"
FROM pg_catalog.pg_class c
     LEFT JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
     LEFT JOIN pg_catalog.pg_am am ON am.oid = c.relam
WHERE c.relkind IN ('r','p','v','m','S','f','')
      AND n.nspname <> 'pg_catalog'
      AND n.nspname !~ '^pg_toast'
      AND n.nspname <> 'information_schema'
  AND pg_catalog.pg_table_is_visible(c.oid)
ORDER BY 1,2;
--> public|lone|sequence|silica
--> public|posts|table|silica
--> public|posts_id_seq|sequence|silica
--> public|tags|table|silica
--> public|users|table|silica
--> public|users_id_seq|sequence|silica
--> public|v|view|silica

--- psql: \di
SELECT n.nspname as "Schema",
  c.relname as "Name",
  CASE c.relkind WHEN 'r' THEN 'table' WHEN 'v' THEN 'view' WHEN 'm' THEN 'materialized view' WHEN
    'i' THEN 'index' WHEN 'S' THEN 'sequence' WHEN 't' THEN 'TOAST table' WHEN 'f' THEN
    'foreign table' WHEN 'p' THEN 'partitioned table' WHEN 'I' THEN 'partitioned index' END as
    "Type",
  pg_catalog.pg_get_userbyid(c.relowner) as "Owner",
  c2.relname as "Table"
FROM pg_catalog.pg_class c
     LEFT JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
     LEFT JOIN pg_catalog.pg_am am ON am.oid = c.relam
     LEFT JOIN pg_catalog.pg_index i ON i.indexrelid = c.oid
     LEFT JOIN pg_catalog.pg_class c2 ON i.indrelid = c2.oid
WHERE c.relkind IN ('i','I','')
      AND n.nspname <> 'pg_catalog'
      AND n.nspname !~ '^pg_toast'
      AND n.nspname <> 'information_schema'
  AND pg_catalog.pg_table_is_visible(c.oid)
ORDER BY 1,2;
--> public|posts_incl|index|silica|posts
--> public|posts_pkey|index|silica|posts
--> public|posts_user|index|silica|posts
--> public|tags_pkey|index|silica|tags
--> public|users_email_key|index|silica|users
--> public|users_pkey|index|silica|users

--- psql: \ds
SELECT n.nspname as "Schema",
  c.relname as "Name",
  CASE c.relkind WHEN 'r' THEN 'table' WHEN 'v' THEN 'view' WHEN 'm' THEN 'materialized view' WHEN
    'i' THEN 'index' WHEN 'S' THEN 'sequence' WHEN 't' THEN 'TOAST table' WHEN 'f' THEN
    'foreign table' WHEN 'p' THEN 'partitioned table' WHEN 'I' THEN 'partitioned index' END as
    "Type",
  pg_catalog.pg_get_userbyid(c.relowner) as "Owner"
FROM pg_catalog.pg_class c
     LEFT JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
WHERE c.relkind IN ('S','')
      AND n.nspname <> 'pg_catalog'
      AND n.nspname !~ '^pg_toast'
      AND n.nspname <> 'information_schema'
  AND pg_catalog.pg_table_is_visible(c.oid)
ORDER BY 1,2;
--> public|lone|sequence|silica
--> public|posts_id_seq|sequence|silica
--> public|users_id_seq|sequence|silica

--- psql: \d users, 2
SELECT c.relchecks, c.relkind, c.relhasindex, c.relhasrules, c.relhastriggers, c.relrowsecurity,
    c.relforcerowsecurity, false AS relhasoids, c.relispartition, '', c.reltablespace, CASE WHEN
    c.reloftype = 0 THEN '' ELSE c.reloftype::pg_catalog.regtype::pg_catalog.text END,
    c.relpersistence, c.relreplident, am.amname
FROM pg_catalog.pg_class c
 LEFT JOIN pg_catalog.pg_class tc ON (c.reltoastrelid = tc.oid)
LEFT JOIN pg_catalog.pg_am am ON (c.relam = am.oid)
WHERE c.oid = 'users'::regclass;
--> 1|r|t|f|t|f|f|f|f||0||p|d|heap

--- psql: \d users, 3
SELECT a.attname,
  pg_catalog.format_type(a.atttypid, a.atttypmod),
  (SELECT pg_catalog.pg_get_expr(d.adbin, d.adrelid, true)
   FROM pg_catalog.pg_attrdef d
   WHERE d.adrelid = a.attrelid AND d.adnum = a.attnum AND a.atthasdef),
  a.attnotnull,
  (SELECT c.collname FROM pg_catalog.pg_collation c, pg_catalog.pg_type t
   WHERE c.oid = a.attcollation AND t.oid = a.atttypid AND a.attcollation <> t.typcollation) AS
    attcollation,
  a.attidentity,
  a.attgenerated
FROM pg_catalog.pg_attribute a
WHERE a.attrelid = 'users'::regclass AND a.attnum > 0 AND NOT a.attisdropped
ORDER BY a.attnum;
--> id|integer|nextval('users_id_seq'::regclass)|t|NULL||
--> email|character varying(100)|NULL|t|NULL||
--> m|mood|'ok'::mood|f|NULL||
--> n|numeric(10,2)|NULL|f|NULL||
--> tags|text[]|NULL|f|NULL||
--> at|timestamp with time zone|now()|f|NULL||
--> c|character(3)|NULL|f|NULL||
--> r|real|NULL|f|NULL||
--> s|smallint|3|f|NULL||
--> j|jsonb|'{}'::jsonb|f|NULL||
--> b|boolean|false|f|NULL||
--> d|date|NULL|f|NULL||
--> Odd name|text|'x'::text|f|NULL||
--> u|uuid|NULL|f|NULL||
--> ts|timestamp(3) without time zone|NULL|f|NULL||
--> f|double precision|NULL|f|NULL||
--> by|bytea|NULL|f|NULL||

--- psql: \d users, 4
SELECT c2.relname, i.indisprimary, i.indisunique, i.indisclustered, i.indisvalid,
    pg_catalog.pg_get_indexdef(i.indexrelid, 0, true),
  pg_catalog.pg_get_constraintdef(con.oid, true), contype, condeferrable, condeferred,
    i.indisreplident, c2.reltablespace
FROM pg_catalog.pg_class c, pg_catalog.pg_class c2, pg_catalog.pg_index i
  LEFT JOIN pg_catalog.pg_constraint con ON (conrelid = i.indrelid AND conindid = i.indexrelid AND
    contype IN ('p','u','x'))
WHERE c.oid = 'users'::regclass AND c.oid = i.indrelid AND i.indexrelid = c2.oid
ORDER BY i.indisprimary DESC, c2.relname;
--> users_pkey|t|t|f|t|CREATE UNIQUE INDEX users_pkey ON users USING btree (id)|PRIMARY KEY (id)|p|f|f|f|0
--> users_email_key|f|t|f|t|CREATE UNIQUE INDEX users_email_key ON users USING btree (email)|UNIQUE (email)|u|f|f|f|0

--- psql: \d users, 5
SELECT r.conname, pg_catalog.pg_get_constraintdef(r.oid, true)
FROM pg_catalog.pg_constraint r
WHERE r.conrelid = 'users'::regclass AND r.contype = 'c'
ORDER BY 1;
--> users_n_check|CHECK (n > 0.5)

--- psql: \d users, 6
SELECT true as sametable, conname,
  pg_catalog.pg_get_constraintdef(r.oid, true) as condef,
  conrelid::pg_catalog.regclass AS ontable
FROM pg_catalog.pg_constraint r
WHERE r.conrelid = 'users'::regclass AND r.contype = 'f'
     AND conparentid = 0
ORDER BY conname;

--- psql: \d users, 7
SELECT conname, conrelid::pg_catalog.regclass AS ontable,
       pg_catalog.pg_get_constraintdef(oid, true) AS condef
  FROM pg_catalog.pg_constraint c
 WHERE confrelid IN (SELECT pg_catalog.pg_partition_ancestors('users'::regclass)
                     UNION ALL VALUES ('users'::regclass::pg_catalog.regclass))
       AND contype = 'f' AND conparentid = 0
ORDER BY conname;
--> posts_user_id_fkey|posts|FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE

--- psql: \d users, 8
SELECT pol.polname, pol.polpermissive,
  CASE WHEN pol.polroles = '{0}' THEN NULL ELSE pg_catalog.array_to_string(array(select rolname
    from pg_catalog.pg_roles where oid = any (pol.polroles) order by 1),',') END,
  pg_catalog.pg_get_expr(pol.polqual, pol.polrelid),
  pg_catalog.pg_get_expr(pol.polwithcheck, pol.polrelid),
  CASE pol.polcmd
    WHEN 'r' THEN 'SELECT'
    WHEN 'a' THEN 'INSERT'
    WHEN 'w' THEN 'UPDATE'
    WHEN 'd' THEN 'DELETE'
    END AS cmd
FROM pg_catalog.pg_policy pol
WHERE pol.polrelid = 'users'::regclass ORDER BY 1;

--- psql: \d users, 9
SELECT oid, stxrelid::pg_catalog.regclass, stxnamespace::pg_catalog.regnamespace::pg_catalog.text
    AS nsp, stxname,
pg_catalog.pg_get_statisticsobjdef_columns(oid) AS columns,
  'd' = any(stxkind) AS ndist_enabled,
  'f' = any(stxkind) AS deps_enabled,
  'm' = any(stxkind) AS mcv_enabled,
stxstattarget
FROM pg_catalog.pg_statistic_ext
WHERE stxrelid = 'users'::regclass
ORDER BY nsp, stxname;

--- psql: \d users, 10
SELECT pubname
     , NULL
     , NULL
FROM pg_catalog.pg_publication p
     JOIN pg_catalog.pg_publication_namespace pn ON p.oid = pn.pnpubid
     JOIN pg_catalog.pg_class pc ON pc.relnamespace = pn.pnnspid
WHERE pc.oid ='users'::regclass and pg_catalog.pg_relation_is_publishable('users'::regclass)
UNION
SELECT pubname
     , pg_get_expr(pr.prqual, c.oid)
     , (CASE WHEN pr.prattrs IS NOT NULL THEN
         (SELECT string_agg(attname, ', ')
           FROM pg_catalog.generate_series(0, pg_catalog.array_upper(pr.prattrs::pg_catalog.int2[],
    1)) s,
                pg_catalog.pg_attribute
          WHERE attrelid = pr.prrelid AND attnum = prattrs[s])
        ELSE NULL END) FROM pg_catalog.pg_publication p
     JOIN pg_catalog.pg_publication_rel pr ON p.oid = pr.prpubid
     JOIN pg_catalog.pg_class c ON c.oid = pr.prrelid
WHERE pr.prrelid = 'users'::regclass
UNION
SELECT pubname
     , NULL
     , NULL
FROM pg_catalog.pg_publication p
WHERE p.puballtables AND pg_catalog.pg_relation_is_publishable('users'::regclass)
ORDER BY 1;

--- psql: \d users, 11
SELECT t.tgname, pg_catalog.pg_get_triggerdef(t.oid, true), t.tgenabled, t.tgisinternal,
  CASE WHEN t.tgparentid != 0 THEN
    (SELECT u.tgrelid::pg_catalog.regclass
     FROM pg_catalog.pg_trigger AS u,
          pg_catalog.pg_partition_ancestors(t.tgrelid) WITH ORDINALITY AS a(relid, depth)
     WHERE u.tgname = t.tgname AND u.tgrelid = a.relid
           AND u.tgparentid = 0
     ORDER BY a.depth LIMIT 1)
  END AS parent
FROM pg_catalog.pg_trigger t
WHERE t.tgrelid = 'users'::regclass AND (NOT t.tgisinternal OR (t.tgisinternal AND t.tgenabled =
    'D'))
ORDER BY 1;

--- psql: \d users, 12
SELECT c.oid::pg_catalog.regclass
FROM pg_catalog.pg_class c, pg_catalog.pg_inherits i
WHERE c.oid = i.inhparent AND i.inhrelid = 'users'::regclass
  AND c.relkind != 'p' AND c.relkind != 'I'
ORDER BY inhseqno;

--- psql: \d users, 13
SELECT c.oid::pg_catalog.regclass, c.relkind, inhdetachpending,
    pg_catalog.pg_get_expr(c.relpartbound, c.oid)
FROM pg_catalog.pg_class c, pg_catalog.pg_inherits i
WHERE c.oid = i.inhrelid AND i.inhparent = 'users'::regclass
ORDER BY pg_catalog.pg_get_expr(c.relpartbound, c.oid) = 'DEFAULT',
    c.oid::pg_catalog.regclass::pg_catalog.text;

--- psql: \d posts_user, 2
SELECT c.relchecks, c.relkind, c.relhasindex, c.relhasrules, c.relhastriggers, c.relrowsecurity,
    c.relforcerowsecurity, false AS relhasoids, c.relispartition, '', c.reltablespace, CASE WHEN
    c.reloftype = 0 THEN '' ELSE c.reloftype::pg_catalog.regtype::pg_catalog.text END,
    c.relpersistence, c.relreplident, am.amname
FROM pg_catalog.pg_class c
 LEFT JOIN pg_catalog.pg_class tc ON (c.reltoastrelid = tc.oid)
LEFT JOIN pg_catalog.pg_am am ON (c.relam = am.oid)
WHERE c.oid = 'posts_user'::regclass;
--> 0|i|f|f|f|f|f|f|f||0||p|n|btree

--- psql: \d posts_user, 3
SELECT a.attname,
  pg_catalog.format_type(a.atttypid, a.atttypmod),
  CASE WHEN a.attnum <= (SELECT i.indnkeyatts FROM pg_catalog.pg_index i WHERE i.indexrelid =
    'posts_user'::regclass) THEN 'yes' ELSE 'no' END AS is_key,
  pg_catalog.pg_get_indexdef(a.attrelid, a.attnum, TRUE) AS indexdef
FROM pg_catalog.pg_attribute a
WHERE a.attrelid = 'posts_user'::regclass AND a.attnum > 0 AND NOT a.attisdropped
ORDER BY a.attnum;
--> user_id|integer|yes|user_id
--> title|text|yes|title

--- psql: \d posts_user, 4
SELECT i.indisunique, i.indisprimary, i.indisclustered, i.indisvalid,
  (NOT i.indimmediate) AND EXISTS (SELECT 1 FROM pg_catalog.pg_constraint WHERE conrelid =
    i.indrelid AND conindid = i.indexrelid AND contype IN ('p','u','x') AND condeferrable) AS
    condeferrable,
  (NOT i.indimmediate) AND EXISTS (SELECT 1 FROM pg_catalog.pg_constraint WHERE conrelid =
    i.indrelid AND conindid = i.indexrelid AND contype IN ('p','u','x') AND condeferred) AS
    condeferred,
i.indisreplident,
i.indnullsnotdistinct,
  a.amname, c2.relname, pg_catalog.pg_get_expr(i.indpred, i.indrelid, true)
FROM pg_catalog.pg_index i, pg_catalog.pg_class c, pg_catalog.pg_class c2, pg_catalog.pg_am a
WHERE i.indexrelid = c.oid AND c.oid = 'posts_user'::regclass AND c.relam = a.oid
AND i.indrelid = c2.oid;
--> f|f|f|t|f|f|f|f|btree|posts|NULL

--- psql: \d v, 2
SELECT c.relchecks, c.relkind, c.relhasindex, c.relhasrules, c.relhastriggers, c.relrowsecurity,
    c.relforcerowsecurity, false AS relhasoids, c.relispartition, '', c.reltablespace, CASE WHEN
    c.reloftype = 0 THEN '' ELSE c.reloftype::pg_catalog.regtype::pg_catalog.text END,
    c.relpersistence, c.relreplident, am.amname
FROM pg_catalog.pg_class c
 LEFT JOIN pg_catalog.pg_class tc ON (c.reltoastrelid = tc.oid)
LEFT JOIN pg_catalog.pg_am am ON (c.relam = am.oid)
WHERE c.oid = 'v'::regclass;
--> 0|v|f|t|f|f|f|f|f||0||p|n|NULL

--- psql: \d v, 3
SELECT a.attname,
  pg_catalog.format_type(a.atttypid, a.atttypmod),
  (SELECT pg_catalog.pg_get_expr(d.adbin, d.adrelid, true)
   FROM pg_catalog.pg_attrdef d
   WHERE d.adrelid = a.attrelid AND d.adnum = a.attnum AND a.atthasdef),
  a.attnotnull,
  (SELECT c.collname FROM pg_catalog.pg_collation c, pg_catalog.pg_type t
   WHERE c.oid = a.attcollation AND t.oid = a.atttypid AND a.attcollation <> t.typcollation) AS
    attcollation,
  a.attidentity,
  a.attgenerated
FROM pg_catalog.pg_attribute a
WHERE a.attrelid = 'v'::regclass AND a.attnum > 0 AND NOT a.attisdropped
ORDER BY a.attnum;
--> id|integer|NULL|f|NULL||
--> email|character varying(100)|NULL|f|NULL||

--- psql: \d users_id_seq, 2
SELECT c.relchecks, c.relkind, c.relhasindex, c.relhasrules, c.relhastriggers, c.relrowsecurity,
    c.relforcerowsecurity, false AS relhasoids, c.relispartition, '', c.reltablespace, CASE WHEN
    c.reloftype = 0 THEN '' ELSE c.reloftype::pg_catalog.regtype::pg_catalog.text END,
    c.relpersistence, c.relreplident, am.amname
FROM pg_catalog.pg_class c
 LEFT JOIN pg_catalog.pg_class tc ON (c.reltoastrelid = tc.oid)
LEFT JOIN pg_catalog.pg_am am ON (c.relam = am.oid)
WHERE c.oid = 'users_id_seq'::regclass;
--> 0|S|f|f|f|f|f|f|f||0||p|n|NULL

--- psql: \d users_id_seq, 3
SELECT pg_catalog.format_type(seqtypid, NULL) AS "Type",
       seqstart AS "Start",
       seqmin AS "Minimum",
       seqmax AS "Maximum",
       seqincrement AS "Increment",
       CASE WHEN seqcycle THEN 'yes' ELSE 'no' END AS "Cycles?",
       seqcache AS "Cache"
FROM pg_catalog.pg_sequence
WHERE seqrelid = 'users_id_seq'::regclass;
--> integer|1|1|2147483647|1|no|1

--- psql: \d users_id_seq, 4
SELECT pg_catalog.quote_ident(nspname) || '.' ||
   pg_catalog.quote_ident(relname) || '.' ||
   pg_catalog.quote_ident(attname),
   d.deptype
FROM pg_catalog.pg_class c
INNER JOIN pg_catalog.pg_depend d ON c.oid=d.refobjid
INNER JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
INNER JOIN pg_catalog.pg_attribute a ON (
 a.attrelid=c.oid AND
 a.attnum=d.refobjsubid)
WHERE d.classid='pg_catalog.pg_class'::pg_catalog.regclass
 AND d.refclassid='pg_catalog.pg_class'::pg_catalog.regclass
 AND d.objid='users_id_seq'::regclass
 AND d.deptype IN ('a', 'i');
--> public.users.id|a

--- psql: \dT
SELECT n.nspname as "Schema",
  pg_catalog.format_type(t.oid, NULL) AS "Name",
  pg_catalog.obj_description(t.oid, 'pg_type') as "Description"
FROM pg_catalog.pg_type t
     LEFT JOIN pg_catalog.pg_namespace n ON n.oid = t.typnamespace
WHERE (t.typrelid = 0 OR (SELECT c.relkind = 'c' FROM pg_catalog.pg_class c WHERE c.oid =
    t.typrelid))
  AND NOT EXISTS(SELECT 1 FROM pg_catalog.pg_type el WHERE el.oid = t.typelem AND el.typarray =
    t.oid)
      AND n.nspname <> 'pg_catalog'
      AND n.nspname <> 'information_schema'
  AND pg_catalog.pg_type_is_visible(t.oid)
ORDER BY 1, 2;
--> public|mood|NULL

--- psql: \df
SELECT n.nspname as "Schema",
  p.proname as "Name",
  pg_catalog.pg_get_function_result(p.oid) as "Result data type",
  pg_catalog.pg_get_function_arguments(p.oid) as "Argument data types",
 CASE p.prokind
  WHEN 'a' THEN 'agg'
  WHEN 'w' THEN 'window'
  WHEN 'p' THEN 'proc'
  ELSE 'func'
 END as "Type"
FROM pg_catalog.pg_proc p
     LEFT JOIN pg_catalog.pg_namespace n ON n.oid = p.pronamespace
WHERE pg_catalog.pg_function_is_visible(p.oid)
      AND n.nspname <> 'pg_catalog'
      AND n.nspname <> 'information_schema'
ORDER BY 1, 2, 4;
--> public|addone|integer|x integer|func

--- information_schema.information_schema_catalog_name
SELECT * FROM information_schema.information_schema_catalog_name;
--> silica

--- information_schema.tables
SELECT * FROM information_schema.tables WHERE table_schema = 'public' ORDER BY table_name;
--> silica|public|posts|BASE TABLE|NULL|NULL|NULL|NULL|NULL|YES|NO|NULL
--> silica|public|tags|BASE TABLE|NULL|NULL|NULL|NULL|NULL|YES|NO|NULL
--> silica|public|users|BASE TABLE|NULL|NULL|NULL|NULL|NULL|YES|NO|NULL
--> silica|public|v|VIEW|NULL|NULL|NULL|NULL|NULL|YES|NO|NULL

--- information_schema.columns
SELECT * FROM information_schema.columns WHERE table_schema = 'public' ORDER BY table_name,
    ordinal_position;
--> silica|public|posts|id|1|NULL|NO|bigint|NULL|NULL|64|2|0|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|int8|NULL|NULL|NULL|NULL|1|NO|YES|ALWAYS|1|1|9223372036854775807|1|NO|NEVER|NULL|YES
--> silica|public|posts|user_id|2|NULL|YES|integer|NULL|NULL|32|2|0|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|int4|NULL|NULL|NULL|NULL|2|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|posts|title|3|NULL|YES|text|NULL|1073741824|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|text|NULL|NULL|NULL|NULL|3|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|posts|len|4|NULL|YES|integer|NULL|NULL|32|2|0|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|int4|NULL|NULL|NULL|NULL|4|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|ALWAYS|length(title)|YES
--> silica|public|tags|a|1|NULL|NO|integer|NULL|NULL|32|2|0|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|int4|NULL|NULL|NULL|NULL|1|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|tags|b|2|NULL|NO|integer|NULL|NULL|32|2|0|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|int4|NULL|NULL|NULL|NULL|2|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|id|1|nextval('users_id_seq'::regclass)|NO|integer|NULL|NULL|32|2|0|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|int4|NULL|NULL|NULL|NULL|1|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|email|2|NULL|NO|character varying|100|400|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|varchar|NULL|NULL|NULL|NULL|2|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|m|3|'ok'::mood|YES|USER-DEFINED|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|public|mood|NULL|NULL|NULL|NULL|3|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|n|4|NULL|YES|numeric|NULL|NULL|10|10|2|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|numeric|NULL|NULL|NULL|NULL|4|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|tags|5|NULL|YES|ARRAY|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|_text|NULL|NULL|NULL|NULL|5|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|at|6|now()|YES|timestamp with time zone|NULL|NULL|NULL|NULL|NULL|6|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|timestamptz|NULL|NULL|NULL|NULL|6|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|c|7|NULL|YES|character|3|12|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|bpchar|NULL|NULL|NULL|NULL|7|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|r|8|NULL|YES|real|NULL|NULL|24|2|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|float4|NULL|NULL|NULL|NULL|8|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|s|9|3|YES|smallint|NULL|NULL|16|2|0|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|int2|NULL|NULL|NULL|NULL|9|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|j|10|'{}'::jsonb|YES|jsonb|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|jsonb|NULL|NULL|NULL|NULL|10|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|b|11|false|YES|boolean|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|bool|NULL|NULL|NULL|NULL|11|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|d|12|NULL|YES|date|NULL|NULL|NULL|NULL|NULL|0|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|date|NULL|NULL|NULL|NULL|12|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|Odd name|13|'x'::text|YES|text|NULL|1073741824|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|text|NULL|NULL|NULL|NULL|13|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|u|14|NULL|YES|uuid|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|uuid|NULL|NULL|NULL|NULL|14|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|ts|15|NULL|YES|timestamp without time zone|NULL|NULL|NULL|NULL|NULL|3|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|timestamp|NULL|NULL|NULL|NULL|15|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|f|16|NULL|YES|double precision|NULL|NULL|53|2|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|float8|NULL|NULL|NULL|NULL|16|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|users|by|17|NULL|YES|bytea|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|bytea|NULL|NULL|NULL|NULL|17|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|v|id|1|NULL|YES|integer|NULL|NULL|32|2|0|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|int4|NULL|NULL|NULL|NULL|1|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES
--> silica|public|v|email|2|NULL|YES|character varying|100|400|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|varchar|NULL|NULL|NULL|NULL|2|NO|NO|NULL|NULL|NULL|NULL|NULL|NO|NEVER|NULL|YES

--- information_schema.table_constraints
SELECT * FROM information_schema.table_constraints WHERE table_schema = 'public' AND
    constraint_name NOT LIKE '%not_null' ORDER BY table_name, constraint_name;
--> silica|public|posts_pkey|silica|public|posts|PRIMARY KEY|NO|NO|YES|NULL
--> silica|public|posts_user_id_fkey|silica|public|posts|FOREIGN KEY|NO|NO|YES|NULL
--> silica|public|fk2|silica|public|tags|FOREIGN KEY|YES|YES|YES|NULL
--> silica|public|tags_pkey|silica|public|tags|PRIMARY KEY|NO|NO|YES|NULL
--> silica|public|users_email_key|silica|public|users|UNIQUE|NO|NO|YES|YES
--> silica|public|users_n_check|silica|public|users|CHECK|NO|NO|YES|NULL
--> silica|public|users_pkey|silica|public|users|PRIMARY KEY|NO|NO|YES|NULL

--- information_schema.key_column_usage
SELECT * FROM information_schema.key_column_usage WHERE table_schema = 'public' ORDER BY
    table_name, constraint_name, ordinal_position;
--> silica|public|posts_pkey|silica|public|posts|id|1|NULL
--> silica|public|posts_user_id_fkey|silica|public|posts|user_id|1|1
--> silica|public|fk2|silica|public|tags|a|1|1
--> silica|public|tags_pkey|silica|public|tags|a|1|NULL
--> silica|public|tags_pkey|silica|public|tags|b|2|NULL
--> silica|public|users_email_key|silica|public|users|email|1|NULL
--> silica|public|users_pkey|silica|public|users|id|1|NULL

--- information_schema.constraint_column_usage
SELECT * FROM information_schema.constraint_column_usage WHERE table_schema = 'public' ORDER BY
    table_name, constraint_name, column_name;
--> silica|public|posts|id|silica|public|fk2
--> silica|public|posts|id|silica|public|posts_pkey
--> silica|public|tags|a|silica|public|tags_pkey
--> silica|public|tags|b|silica|public|tags_pkey
--> silica|public|users|id|silica|public|posts_user_id_fkey
--> silica|public|users|email|silica|public|users_email_key
--> silica|public|users|n|silica|public|users_n_check
--> silica|public|users|id|silica|public|users_pkey

--- information_schema.constraint_table_usage
SELECT * FROM information_schema.constraint_table_usage WHERE table_schema = 'public' ORDER BY
    table_name, constraint_name;
--> silica|public|posts|silica|public|fk2
--> silica|public|posts|silica|public|posts_pkey
--> silica|public|tags|silica|public|tags_pkey
--> silica|public|users|silica|public|posts_user_id_fkey
--> silica|public|users|silica|public|users_email_key
--> silica|public|users|silica|public|users_pkey

--- information_schema.referential_constraints
SELECT * FROM information_schema.referential_constraints ORDER BY constraint_name;
--> silica|public|fk2|silica|public|posts_pkey|NONE|CASCADE|SET NULL
--> silica|public|posts_user_id_fkey|silica|public|users_pkey|NONE|NO ACTION|CASCADE

--- information_schema.check_constraints
SELECT * FROM information_schema.check_constraints WHERE constraint_schema = 'public' AND
    constraint_name NOT LIKE '%not_null';
--> silica|public|users_n_check|((n > 0.5))

--- information_schema.views
SELECT table_catalog, table_schema, table_name, check_option, is_updatable, is_insertable_into,
    is_trigger_updatable, is_trigger_deletable, is_trigger_insertable_into FROM
    information_schema.views WHERE table_schema = 'public';
--> silica|public|v|NONE|YES|YES|NO|NO|NO

--- information_schema.sequences
SELECT * FROM information_schema.sequences ORDER BY sequence_name;
--> silica|public|lone|bigint|64|2|0|1|1|1000|5|YES
--> silica|public|users_id_seq|integer|32|2|0|1|1|2147483647|1|NO

--- information_schema.routines
SELECT routine_schema, routine_name, routine_type, data_type, type_udt_schema, type_udt_name,
    routine_body, routine_definition, external_language, parameter_style, is_deterministic,
    sql_data_access, is_null_call, security_type FROM information_schema.routines WHERE
    specific_schema = 'public';
--> public|addone|FUNCTION|integer|pg_catalog|int4|SQL|SELECT x + 1|SQL|GENERAL|NO|MODIFIES|NO|INVOKER

--- information_schema.parameters
SELECT ordinal_position, parameter_mode, is_result, as_locator, parameter_name, data_type,
    udt_schema, udt_name, dtd_identifier, parameter_default FROM information_schema.parameters
    WHERE specific_schema = 'public';
--> 1|IN|NO|NO|x|integer|pg_catalog|int4|1|NULL

--- information_schema.triggers
SELECT * FROM information_schema.triggers;

--- information_schema.table_privileges
SELECT * FROM information_schema.table_privileges WHERE table_schema = 'public' ORDER BY
    table_name, privilege_type;
--> silica|silica|silica|public|posts|DELETE|YES|NO
--> silica|silica|silica|public|posts|INSERT|YES|NO
--> silica|silica|silica|public|posts|REFERENCES|YES|NO
--> silica|silica|silica|public|posts|SELECT|YES|YES
--> silica|silica|silica|public|posts|TRIGGER|YES|NO
--> silica|silica|silica|public|posts|TRUNCATE|YES|NO
--> silica|silica|silica|public|posts|UPDATE|YES|NO
--> silica|silica|silica|public|tags|DELETE|YES|NO
--> silica|silica|silica|public|tags|INSERT|YES|NO
--> silica|silica|silica|public|tags|REFERENCES|YES|NO
--> silica|silica|silica|public|tags|SELECT|YES|YES
--> silica|silica|silica|public|tags|TRIGGER|YES|NO
--> silica|silica|silica|public|tags|TRUNCATE|YES|NO
--> silica|silica|silica|public|tags|UPDATE|YES|NO
--> silica|silica|silica|public|users|DELETE|YES|NO
--> silica|silica|silica|public|users|INSERT|YES|NO
--> silica|silica|silica|public|users|REFERENCES|YES|NO
--> silica|silica|silica|public|users|SELECT|YES|YES
--> silica|silica|silica|public|users|TRIGGER|YES|NO
--> silica|silica|silica|public|users|TRUNCATE|YES|NO
--> silica|silica|silica|public|users|UPDATE|YES|NO
--> silica|silica|silica|public|v|DELETE|YES|NO
--> silica|silica|silica|public|v|INSERT|YES|NO
--> silica|silica|silica|public|v|REFERENCES|YES|NO
--> silica|silica|silica|public|v|SELECT|YES|YES
--> silica|silica|silica|public|v|TRIGGER|YES|NO
--> silica|silica|silica|public|v|TRUNCATE|YES|NO
--> silica|silica|silica|public|v|UPDATE|YES|NO

--- information_schema.role_table_grants
SELECT * FROM information_schema.role_table_grants WHERE table_schema = 'public' ORDER BY
    table_name, privilege_type;
--> silica|silica|silica|public|posts|DELETE|YES|NO
--> silica|silica|silica|public|posts|INSERT|YES|NO
--> silica|silica|silica|public|posts|REFERENCES|YES|NO
--> silica|silica|silica|public|posts|SELECT|YES|YES
--> silica|silica|silica|public|posts|TRIGGER|YES|NO
--> silica|silica|silica|public|posts|TRUNCATE|YES|NO
--> silica|silica|silica|public|posts|UPDATE|YES|NO
--> silica|silica|silica|public|tags|DELETE|YES|NO
--> silica|silica|silica|public|tags|INSERT|YES|NO
--> silica|silica|silica|public|tags|REFERENCES|YES|NO
--> silica|silica|silica|public|tags|SELECT|YES|YES
--> silica|silica|silica|public|tags|TRIGGER|YES|NO
--> silica|silica|silica|public|tags|TRUNCATE|YES|NO
--> silica|silica|silica|public|tags|UPDATE|YES|NO
--> silica|silica|silica|public|users|DELETE|YES|NO
--> silica|silica|silica|public|users|INSERT|YES|NO
--> silica|silica|silica|public|users|REFERENCES|YES|NO
--> silica|silica|silica|public|users|SELECT|YES|YES
--> silica|silica|silica|public|users|TRIGGER|YES|NO
--> silica|silica|silica|public|users|TRUNCATE|YES|NO
--> silica|silica|silica|public|users|UPDATE|YES|NO
--> silica|silica|silica|public|v|DELETE|YES|NO
--> silica|silica|silica|public|v|INSERT|YES|NO
--> silica|silica|silica|public|v|REFERENCES|YES|NO
--> silica|silica|silica|public|v|SELECT|YES|YES
--> silica|silica|silica|public|v|TRIGGER|YES|NO
--> silica|silica|silica|public|v|TRUNCATE|YES|NO
--> silica|silica|silica|public|v|UPDATE|YES|NO

--- information_schema.column_privileges
SELECT * FROM information_schema.column_privileges WHERE table_name = 'v' ORDER BY column_name,
    privilege_type;
--> silica|silica|silica|public|v|email|INSERT|YES
--> silica|silica|silica|public|v|email|REFERENCES|YES
--> silica|silica|silica|public|v|email|SELECT|YES
--> silica|silica|silica|public|v|email|UPDATE|YES
--> silica|silica|silica|public|v|id|INSERT|YES
--> silica|silica|silica|public|v|id|REFERENCES|YES
--> silica|silica|silica|public|v|id|SELECT|YES
--> silica|silica|silica|public|v|id|UPDATE|YES

--- information_schema.column_udt_usage
SELECT * FROM information_schema.column_udt_usage WHERE table_schema = 'public' ORDER BY
    table_name, column_name;
--> silica|pg_catalog|int8|silica|public|posts|id
--> silica|pg_catalog|int4|silica|public|posts|len
--> silica|pg_catalog|text|silica|public|posts|title
--> silica|pg_catalog|int4|silica|public|posts|user_id
--> silica|pg_catalog|int4|silica|public|tags|a
--> silica|pg_catalog|int4|silica|public|tags|b
--> silica|pg_catalog|text|silica|public|users|Odd name
--> silica|pg_catalog|timestamptz|silica|public|users|at
--> silica|pg_catalog|bool|silica|public|users|b
--> silica|pg_catalog|bytea|silica|public|users|by
--> silica|pg_catalog|bpchar|silica|public|users|c
--> silica|pg_catalog|date|silica|public|users|d
--> silica|pg_catalog|varchar|silica|public|users|email
--> silica|pg_catalog|float8|silica|public|users|f
--> silica|pg_catalog|int4|silica|public|users|id
--> silica|pg_catalog|jsonb|silica|public|users|j
--> silica|public|mood|silica|public|users|m
--> silica|pg_catalog|numeric|silica|public|users|n
--> silica|pg_catalog|float4|silica|public|users|r
--> silica|pg_catalog|int2|silica|public|users|s
--> silica|pg_catalog|_text|silica|public|users|tags
--> silica|pg_catalog|timestamp|silica|public|users|ts
--> silica|pg_catalog|uuid|silica|public|users|u
--> silica|pg_catalog|varchar|silica|public|v|email
--> silica|pg_catalog|int4|silica|public|v|id

--- information_schema.element_types
SELECT * FROM information_schema.element_types WHERE object_schema = 'public' ORDER BY object_name,
    collection_type_identifier;
--> silica|public|users|TABLE|5|text|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|NULL|silica|pg_catalog|text|NULL|NULL|NULL|NULL|a5

--- information_schema.schemata
SELECT catalog_name, schema_name, default_character_set_name, sql_path FROM
    information_schema.schemata WHERE schema_name <> 'pg_toast' ORDER BY 2;
--> silica|information_schema|NULL|NULL
--> silica|pg_catalog|NULL|NULL
--> silica|public|NULL|NULL

--- TypeORM: tables
SELECT "table_schema", "table_name", obj_description(('"' || "table_schema" || '"."' ||
    "table_name" || '"')::regclass, 'pg_class') AS table_comment FROM "information_schema"."tables"
    WHERE ("table_schema" = 'public' AND "table_name" = 'users');
--> public|users|people

--- TypeORM: columns
SELECT columns.table_name, columns.column_name, columns.data_type, ('"' || "udt_schema" || '"."' ||
    "udt_name" || '"')::"regtype" AS "regtype", pg_catalog.format_type("col_attr"."atttypid",
    "col_attr"."atttypmod") AS "format_type" FROM "information_schema"."columns" LEFT JOIN
    "pg_catalog"."pg_attribute" AS "col_attr" ON "col_attr"."attname" = "columns"."column_name" AND
    "col_attr"."attrelid" = ( SELECT "cls"."oid" FROM "pg_catalog"."pg_class" AS "cls" LEFT JOIN
    "pg_catalog"."pg_namespace" AS "ns" ON "ns"."oid" = "cls"."relnamespace" WHERE "cls"."relname"
    = "columns"."table_name" AND "ns"."nspname" = "columns"."table_schema" ) WHERE ("table_schema"
    = 'public' AND "table_name" = 'users') ORDER BY ordinal_position;
--> users|id|integer|integer|integer
--> users|email|character varying|character varying|character varying(100)
--> users|m|USER-DEFINED|mood|mood
--> users|n|numeric|numeric|numeric(10,2)
--> users|tags|ARRAY|text[]|text[]
--> users|at|timestamp with time zone|timestamp with time zone|timestamp with time zone
--> users|c|character|character|character(3)
--> users|r|real|real|real
--> users|s|smallint|smallint|smallint
--> users|j|jsonb|jsonb|jsonb
--> users|b|boolean|boolean|boolean
--> users|d|date|date|date
--> users|Odd name|text|text|text
--> users|u|uuid|uuid|uuid
--> users|ts|timestamp without time zone|timestamp without time zone|timestamp(3) without time zone
--> users|f|double precision|double precision|double precision
--> users|by|bytea|bytea|bytea

--- Django: a table
SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name
    = 'users');
--> t

--- Laravel: a table
SELECT * FROM information_schema.tables WHERE table_name = 'users' AND table_schema =
    current_schema();
--> silica|public|users|BASE TABLE|NULL|NULL|NULL|NULL|NULL|YES|NO|NULL

--- Sequelize: columns
SELECT pk.constraint_type as "Constraint",c.column_name as "Field",c.column_default as
    "Default",c.is_nullable as "Null",(CASE WHEN c.udt_name = 'hstore' THEN c.udt_name ELSE
    c.data_type END) || (CASE WHEN c.character_maximum_length IS NOT NULL THEN '(' ||
    c.character_maximum_length || ')' ELSE '' END) as "Type",(SELECT array_agg(e.enumlabel) FROM
    pg_catalog.pg_type t JOIN pg_catalog.pg_enum e ON t.oid=e.enumtypid WHERE t.typname=c.udt_name)
    AS "special",(SELECT pgd.description FROM pg_catalog.pg_statio_all_tables AS st INNER JOIN
    pg_catalog.pg_description pgd on (pgd.objoid=st.relid) WHERE c.ordinal_position=pgd.objsubid
    AND c.table_name=st.relname) AS "Comment" FROM information_schema.columns c LEFT JOIN (SELECT
    tc.table_schema, tc.table_name, cu.column_name, tc.constraint_type FROM
    information_schema.TABLE_CONSTRAINTS tc JOIN information_schema.KEY_COLUMN_USAGE cu ON
    tc.table_schema=cu.table_schema and tc.table_name=cu.table_name and
    tc.constraint_name=cu.constraint_name and tc.constraint_type='PRIMARY KEY') pk ON
    pk.table_schema=c.table_schema AND pk.table_name=c.table_name AND pk.column_name=c.column_name
    WHERE c.table_name = 'users' AND c.table_schema = 'public';
--> PRIMARY KEY|id|nextval('users_id_seq'::regclass)|NO|integer|NULL|NULL
--> NULL|email|NULL|NO|character varying(100)|NULL|where to write
--> NULL|m|'ok'::mood|YES|USER-DEFINED|{sad,ok}|NULL
--> NULL|n|NULL|YES|numeric|NULL|NULL
--> NULL|tags|NULL|YES|ARRAY|NULL|NULL
--> NULL|at|now()|YES|timestamp with time zone|NULL|NULL
--> NULL|c|NULL|YES|character(3)|NULL|NULL
--> NULL|r|NULL|YES|real|NULL|NULL
--> NULL|s|3|YES|smallint|NULL|NULL
--> NULL|j|'{}'::jsonb|YES|jsonb|NULL|NULL
--> NULL|b|false|YES|boolean|NULL|NULL
--> NULL|d|NULL|YES|date|NULL|NULL
--> NULL|Odd name|'x'::text|YES|text|NULL|NULL
--> NULL|u|NULL|YES|uuid|NULL|NULL
--> NULL|ts|NULL|YES|timestamp without time zone|NULL|NULL
--> NULL|f|NULL|YES|double precision|NULL|NULL
--> NULL|by|NULL|YES|bytea|NULL|NULL

--- Sequelize: foreign keys
SELECT DISTINCT tc.constraint_name as constraint_name, tc.constraint_schema as constraint_schema,
    tc.table_name as table_name, kcu.column_name as column_name, ccu.table_name AS
    referenced_table_name, ccu.column_name AS referenced_column_name FROM
    information_schema.table_constraints AS tc JOIN information_schema.key_column_usage AS kcu ON
    tc.constraint_name = kcu.constraint_name JOIN information_schema.constraint_column_usage AS ccu
    ON ccu.constraint_name = tc.constraint_name WHERE constraint_type = 'FOREIGN KEY' AND
    tc.table_name = 'posts';
--> posts_user_id_fkey|public|posts|user_id|users|id

--- Prisma: columns
SELECT info.table_name, info.column_name, format_type(att.atttypid, att.atttypmod) AS
    formatted_type, info.numeric_precision, info.numeric_scale, info.numeric_precision_radix,
    info.datetime_precision, info.data_type, info.udt_schema AS type_schema_name, info.udt_name AS
    full_data_type, pg_get_expr(attdef.adbin, attdef.adrelid) AS column_default, info.is_nullable,
    info.is_identity, info.character_maximum_length, col_description(att.attrelid,
    ordinal_position) AS description FROM information_schema.columns info JOIN pg_attribute att ON
    att.attname = info.column_name JOIN ( SELECT pg_class.oid, relname, pg_namespace.nspname as
    namespace FROM pg_class JOIN pg_namespace on pg_namespace.oid = pg_class.relnamespace AND
    pg_namespace.nspname = ANY ( ARRAY['public'] ) WHERE reltype > 0 ) as oid on oid.oid =
    att.attrelid AND relname = info.table_name AND namespace = info.table_schema LEFT OUTER JOIN
    pg_attrdef attdef ON attdef.adrelid = att.attrelid AND attdef.adnum = att.attnum AND
    table_schema = namespace WHERE table_schema = ANY ( ARRAY['public'] ) ORDER BY table_name,
    ordinal_position;
--> posts|id|bigint|64|0|2|NULL|bigint|pg_catalog|int8|NULL|NO|YES|NULL|NULL
--> posts|user_id|integer|32|0|2|NULL|integer|pg_catalog|int4|NULL|YES|NO|NULL|NULL
--> posts|title|text|NULL|NULL|NULL|NULL|text|pg_catalog|text|NULL|YES|NO|NULL|NULL
--> posts|len|integer|32|0|2|NULL|integer|pg_catalog|int4|length(title)|YES|NO|NULL|NULL
--> tags|a|integer|32|0|2|NULL|integer|pg_catalog|int4|NULL|NO|NO|NULL|NULL
--> tags|b|integer|32|0|2|NULL|integer|pg_catalog|int4|NULL|NO|NO|NULL|NULL
--> users|id|integer|32|0|2|NULL|integer|pg_catalog|int4|nextval('users_id_seq'::regclass)|NO|NO|NULL|NULL
--> users|email|character varying(100)|NULL|NULL|NULL|NULL|character varying|pg_catalog|varchar|NULL|NO|NO|100|where to write
--> users|m|mood|NULL|NULL|NULL|NULL|USER-DEFINED|public|mood|'ok'::mood|YES|NO|NULL|NULL
--> users|n|numeric(10,2)|10|2|10|NULL|numeric|pg_catalog|numeric|NULL|YES|NO|NULL|NULL
--> users|tags|text[]|NULL|NULL|NULL|NULL|ARRAY|pg_catalog|_text|NULL|YES|NO|NULL|NULL
--> users|at|timestamp with time zone|NULL|NULL|NULL|6|timestamp with time zone|pg_catalog|timestamptz|now()|YES|NO|NULL|NULL
--> users|c|character(3)|NULL|NULL|NULL|NULL|character|pg_catalog|bpchar|NULL|YES|NO|3|NULL
--> users|r|real|24|NULL|2|NULL|real|pg_catalog|float4|NULL|YES|NO|NULL|NULL
--> users|s|smallint|16|0|2|NULL|smallint|pg_catalog|int2|3|YES|NO|NULL|NULL
--> users|j|jsonb|NULL|NULL|NULL|NULL|jsonb|pg_catalog|jsonb|'{}'::jsonb|YES|NO|NULL|NULL
--> users|b|boolean|NULL|NULL|NULL|NULL|boolean|pg_catalog|bool|false|YES|NO|NULL|NULL
--> users|d|date|NULL|NULL|NULL|0|date|pg_catalog|date|NULL|YES|NO|NULL|NULL
--> users|Odd name|text|NULL|NULL|NULL|NULL|text|pg_catalog|text|'x'::text|YES|NO|NULL|NULL
--> users|u|uuid|NULL|NULL|NULL|NULL|uuid|pg_catalog|uuid|NULL|YES|NO|NULL|NULL
--> users|ts|timestamp(3) without time zone|NULL|NULL|NULL|3|timestamp without time zone|pg_catalog|timestamp|NULL|YES|NO|NULL|NULL
--> users|f|double precision|53|NULL|2|NULL|double precision|pg_catalog|float8|NULL|YES|NO|NULL|NULL
--> users|by|bytea|NULL|NULL|NULL|NULL|bytea|pg_catalog|bytea|NULL|YES|NO|NULL|NULL
--> v|id|integer|32|0|2|NULL|integer|pg_catalog|int4|NULL|YES|NO|NULL|NULL
--> v|email|character varying(100)|NULL|NULL|NULL|NULL|character varying|pg_catalog|varchar|NULL|YES|NO|100|NULL

--- Prisma: sequences
SELECT sequence_schema, sequence_name, start_value, minimum_value, maximum_value, increment,
    cycle_option FROM information_schema.sequences WHERE sequence_schema NOT IN
    ('information_schema', 'pg_catalog') ORDER BY 2;
--> public|lone|1|1|1000|5|YES
--> public|users_id_seq|1|1|2147483647|1|NO
