SELECT extract(nix from now());
--> ERROR 22023: unit "nix" not recognized for type timestamp with time zone
SELECT extract(nix from now()::timestamp);
--> ERROR 22023: unit "nix" not recognized for type timestamp without time zone
SELECT extract(nix from current_date);
--> ERROR 22023: unit "nix" not recognized for type date
SELECT extract(NIX from '1 day'::interval);
--> ERROR 22023: unit "nix" not recognized for type interval
SELECT extract(nix from '10:00'::time);
--> ERROR 22023: unit "nix" not recognized for type time without time zone
SELECT extract(hour from current_date);
--> ERROR 0A000: unit "hour" not supported for type date
SELECT extract(timezone from current_date);
--> ERROR 0A000: unit "timezone" not supported for type date
SELECT extract(timezone from localtimestamp);
--> ERROR 0A000: unit "timezone" not supported for type timestamp without time zone
SELECT extract(dow from '1 day'::interval);
--> ERROR 0A000: unit "dow" not supported for type interval
SELECT extract(week from '1 day'::interval);
--> ERROR 0A000: unit "week" not supported for type interval
SELECT extract(day from '10:00'::time);
--> ERROR 0A000: unit "day" not supported for type time without time zone
SELECT extract(timezone from '10:00'::time);
--> ERROR 0A000: unit "timezone" not supported for type time without time zone
SELECT date_part('nix', current_date);
--> ERROR 22023: unit "nix" not recognized for type timestamp without time zone
SELECT date_part('hour', date '2024-01-01');
--> 0
SELECT date_part('timezone', date '2024-01-01');
--> ERROR 0A000: unit "timezone" not supported for type timestamp without time zone
SELECT date_part('timezone', now()::timestamp);
--> ERROR 0A000: unit "timezone" not supported for type timestamp without time zone
SELECT date_part('nix', '1 day'::interval);
--> ERROR 22023: unit "nix" not recognized for type interval
SELECT date_part('dow', '10:00'::time);
--> ERROR 0A000: unit "dow" not supported for type time without time zone
SELECT date_trunc('nix', now());
--> ERROR 22023: unit "nix" not recognized for type timestamp with time zone
SELECT date_trunc('nix', current_date);
--> ERROR 22023: unit "nix" not recognized for type timestamp with time zone
SELECT date_trunc('nix', '1 day'::interval);
--> ERROR 22023: unit "nix" not recognized for type interval
SELECT date_trunc('nix', now()::timestamp);
--> ERROR 22023: unit "nix" not recognized for type timestamp without time zone
SELECT date_trunc('dow', now());
--> ERROR 22023: unit "dow" not recognized for type timestamp with time zone
SELECT date_trunc('dow', now()::timestamp);
--> ERROR 22023: unit "dow" not recognized for type timestamp without time zone
SELECT date_trunc('week', '1 day'::interval);
--> ERROR 0A000: unit "week" not supported for type interval
SELECT date_trunc('epoch', '1 day'::interval);
--> ERROR 22023: unit "epoch" not recognized for type interval
SELECT date_trunc('epoch', current_date);
--> ERROR 22023: unit "epoch" not recognized for type timestamp with time zone
SELECT date_trunc('timezone', now());
--> ERROR 0A000: unit "timezone" not supported for type timestamp with time zone
SELECT date_part('a very long name of a unit that nobody knows and nobody wants to know, really', now());
--> ERROR 22023: unit "a very long name of a unit that nobody knows and nobody wants t" not recognized for type timestamp with time zone
SELECT date_trunc('week', time '10:00');
--> ERROR 0A000: unit "week" not supported for type interval
SELECT date_trunc('hour', time '10:20');
--> 10:00:00
SELECT date_trunc('dow', now());
--> ERROR 22023: unit "dow" not recognized for type timestamp with time zone
SELECT date_trunc('dow', '1 day'::interval);
--> ERROR 22023: unit "dow" not recognized for type interval
SELECT date_trunc('isodow', now());
--> ERROR 22023: unit "isodow" not recognized for type timestamp with time zone
SELECT date_trunc('isodow', '1 day'::interval);
--> ERROR 22023: unit "isodow" not recognized for type interval
SELECT date_trunc('doy', now());
--> ERROR 22023: unit "doy" not recognized for type timestamp with time zone
SELECT date_trunc('doy', '1 day'::interval);
--> ERROR 22023: unit "doy" not recognized for type interval
SELECT date_trunc('isoyear', now());
--> ERROR 22023: unit "isoyear" not recognized for type timestamp with time zone
SELECT date_trunc('isoyear', '1 day'::interval);
--> ERROR 22023: unit "isoyear" not recognized for type interval
SELECT date_trunc('julian', now());
--> ERROR 22023: unit "julian" not recognized for type timestamp with time zone
SELECT date_trunc('julian', '1 day'::interval);
--> ERROR 22023: unit "julian" not recognized for type interval
SELECT date_trunc('epoch', now());
--> ERROR 22023: unit "epoch" not recognized for type timestamp with time zone
SELECT date_trunc('epoch', '1 day'::interval);
--> ERROR 22023: unit "epoch" not recognized for type interval
SELECT date_trunc('timezone', now());
--> ERROR 0A000: unit "timezone" not supported for type timestamp with time zone
SELECT date_trunc('timezone', '1 day'::interval);
--> ERROR 0A000: unit "timezone" not supported for type interval
SELECT date_trunc('timezone_hour', now());
--> ERROR 0A000: unit "timezone_hour" not supported for type timestamp with time zone
SELECT date_trunc('timezone_hour', '1 day'::interval);
--> ERROR 0A000: unit "timezone_hour" not supported for type interval
SELECT date_trunc('timezone_minute', now());
--> ERROR 0A000: unit "timezone_minute" not supported for type timestamp with time zone
SELECT date_trunc('timezone_minute', '1 day'::interval);
--> ERROR 0A000: unit "timezone_minute" not supported for type interval
