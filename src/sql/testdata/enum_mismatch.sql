CREATE TYPE mood AS ENUM ('sad', 'happy');
CREATE TYPE tone AS ENUM ('sad', 'loud');
SELECT 'sad'::mood = 'sad'::tone;
--> ERROR 42883: operator does not exist: mood = tone
SELECT 'sad'::mood IN ('sad'::tone);
--> ERROR 42883: operator does not exist: mood = tone
SELECT 'sad'::mood IN (SELECT 'sad'::tone);
--> ERROR 42883: operator does not exist: mood = tone
SELECT 'sad'::mood = ANY (ARRAY['sad']::tone[]);
--> ERROR 42883: operator does not exist: mood = tone
SELECT 'sad'::mood < ALL (ARRAY['sad']::tone[]);
--> ERROR 42883: operator does not exist: mood < tone
SELECT ARRAY['sad']::mood[] || 'sad'::tone;
--> ERROR 42883: operator does not exist: mood[] || tone
SELECT ARRAY['sad']::mood[] || ARRAY['sad']::tone[];
--> ERROR 42883: operator does not exist: mood[] || tone[]
SELECT ARRAY['sad']::mood[] @> ARRAY['sad']::tone[];
--> ERROR 42883: operator does not exist: mood[] @> tone[]
SELECT ARRAY['sad']::mood[] && ARRAY['sad']::tone[];
--> ERROR 42883: operator does not exist: mood[] && tone[]
SELECT ARRAY['sad']::mood[] = ARRAY['sad']::text[];
--> ERROR 42883: operator does not exist: mood[] = text[]
SELECT array_append(ARRAY['sad']::mood[], 'sad'::tone);
--> ERROR 42883: function array_append(mood[], tone) does not exist
SELECT array_position(ARRAY['sad']::mood[], 'sad'::text);
--> ERROR 42883: function array_position(mood[], text) does not exist
SELECT nullif('sad'::mood, 'sad'::tone);
--> ERROR 42883: operator does not exist: mood = tone
SELECT 'sad'::mood IS DISTINCT FROM 'sad'::tone;
--> ERROR 42883: operator does not exist: mood = tone
SELECT CASE 'sad'::mood WHEN 'sad'::tone THEN 1 END;
--> ERROR 42883: operator does not exist: mood = tone
