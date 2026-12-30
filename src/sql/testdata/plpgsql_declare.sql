do $$ declare x int := 42; begin declare y int := x + 1; x int := x + 2; z int := x * 10; begin raise notice 'x = %, y = %, z = %', x, y, z; end; end; $$;
--> NOTICE: x = 44, y = 43, z = 440
create function g1(in i int, out j int) as $$ begin j := i + 1; end $$ language plpgsql;
create or replace function g1(inout i int) as $$ begin i := i + 10; end $$ language plpgsql;
select * from g1(4);
--> 14
create or replace function g1(i int) returns int as $$ begin return i + 5; end $$ language plpgsql;
select * from g1(4);
--> 9
create or replace function g1(i int, out j bigint) as $$ begin j := i + 5; end $$ language plpgsql;
--> ERROR 42P13: cannot change return type of existing function
create function g2(i int, out a int, out b int) as $$ begin a := i; b := 2; end $$ language plpgsql;
create or replace function g2(i int, out a int, out c int) as $$ begin a := i; c := 2; end $$ language plpgsql;
--> ERROR 42P13: cannot change return type of existing function
create or replace function g2(inout i int, out b int) as $$ begin b := 2; end $$ language plpgsql;
--> ERROR 42P13: cannot change return type of existing function
do $$ declare total int := 5; begin declare total int := total + 1; c cursor for select total; r int; begin open c; fetch c into r; raise notice '% %', total, r; end; end $$;
--> NOTICE: 6 6
do $$ declare a int := b; b int := 1; begin raise notice '%', a; end $$;
--> ERROR 42703: column "b" does not exist
do $$ declare a int := a; begin raise notice '%', a; end $$;
--> ERROR 42703: column "a" does not exist
do $$ <<o>> declare a int := 1; begin <<i>> declare a int := o.a + 1; c int := i.a + o.a; begin raise notice '% % %', a, o.a, c; end; end $$;
--> NOTICE: 2 1 3
