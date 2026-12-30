CREATE TABLE lg (kind text, rel regclass);
SELECT 'lg'::regclass UNION ALL SELECT 'pg_class'::regclass;
--> lg
--> pg_class
CREATE FUNCTION f3() RETURNS SETOF regclass LANGUAGE sql AS $$ SELECT 'lg'::regclass $$;
SELECT * FROM f3();
--> lg
SELECT f3();
--> lg
CREATE FUNCTION f4() RETURNS regclass LANGUAGE sql AS $$ SELECT 'lg'::regclass $$;
SELECT * FROM f4();
--> lg
SELECT f4(), f4()::text;
--> lg|lg
CREATE FUNCTION f5() RETURNS TABLE (a regclass, b int) LANGUAGE sql AS $$ SELECT 'lg'::regclass, 1 $$;
SELECT * FROM f5();
--> lg|1
SELECT f5();
--> (lg,1)
