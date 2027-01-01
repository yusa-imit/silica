create table p (a int, b int, d int) partition by range (a);
create table p1 partition of p for values from (0) to (10);
create table p2 partition of p for values from (10) to (20) partition by range (d);
create table p2a partition of p2 for values from (0) to (10);
create table p2b partition of p2 for values from (10) to (20);
create function ch() returns trigger language plpgsql as $$ begin new.b := new.b + 1; return new; end $$;
create function tr() returns trigger language plpgsql as $$ begin raise notice '%', (select string_agg(o::text, ' ' order by o) from o); return null; end $$;
truncate p; insert into p values (1, 0, 1), (2, 0, 2), (12, 0, 16), (13, 0, 17);
update p set a = case when a = 1 then 15 else a + 1 end, b = b + 10 where a < 100;
select * from p order by 1, 2, 3;
--> 3|10|2
--> 13|10|16
--> 14|10|17
--> 15|10|1
create trigger t1 before update or insert on p1 for each row execute function ch();
truncate p; insert into p values (1, 0, 1), (2, 0, 2), (12, 0, 16), (13, 0, 17);
update p set a = case when a = 1 then 15 else a + 1 end, b = b + 10 where a < 100;
select * from p order by 1, 2, 3;
--> 3|12|2
--> 13|10|16
--> 14|10|17
--> 15|12|1
create trigger t1 before update or insert on p2a for each row execute function ch();
truncate p; insert into p values (1, 0, 1), (2, 0, 2), (12, 0, 16), (13, 0, 17);
update p set a = case when a = 1 then 15 else a + 1 end, b = b + 10 where a < 100;
select * from p order by 1, 2, 3;
--> 3|12|2
--> 13|10|16
--> 14|10|17
--> 15|13|1
create trigger t1 before update or insert on p2b for each row execute function ch();
truncate p; insert into p values (1, 0, 1), (2, 0, 2), (12, 0, 16), (13, 0, 17);
update p set a = case when a = 1 then 15 else a + 1 end, b = b + 10 where a < 100;
select * from p order by 1, 2, 3;
--> 3|12|2
--> 13|12|16
--> 14|12|17
--> 15|13|1
create trigger t2 after update on p referencing old table as o for each statement execute function tr();
truncate p; insert into p values (1, 0, 1), (2, 0, 2), (12, 0, 16), (13, 0, 17);
update p set a = case when a = 1 then 15 else a + 1 end, b = b + 10 where a < 100;
--> NOTICE: (1,1,1) (2,1,2) (12,1,16) (13,1,17)
select * from p order by 1, 2, 3;
--> 3|12|2
--> 13|12|16
--> 14|12|17
--> 15|13|1
drop table p;
drop function ch();
drop function tr();
create table p (a int, b int) partition by range (a);
create table p1 partition of p for values from (0) to (10);
create table p2 partition of p for values from (10) to (20);
create function ok(x int) returns bool language plpgsql volatile as $$ begin return x is not null; end $$;
alter table p add check (ok(b));
insert into p select i, 0 from generate_series(0, 9) i;
update p set a = a + 10, b = b + 1;
select a, b from p order by 1;
--> 10|1
--> 11|1
--> 12|1
--> 13|1
--> 14|1
--> 15|1
--> 16|1
--> 17|1
--> 18|1
--> 19|1
create table q (a int, b int) partition by range (a);
create table q1 partition of q for values from (0) to (10);
create table q2 partition of q for values from (10) to (40);
create function ch() returns trigger language plpgsql as $$ begin new.b := new.b + 1; return new; end $$;
create trigger t before insert on q2 for each row execute function ch();
insert into q select i, 0 from generate_series(0, 9) i;
insert into q select a + 10, b from q;
select count(*), max(a), max(b) from q;
--> 20|19|1
delete from q;
insert into q select i, 0 from generate_series(0, 9) i;
merge into q using (select 1) s(x) on true when matched then update set a = a + 10, b = b + 1;
select a, b from q order by 1;
--> 10|2
--> 11|2
--> 12|2
--> 13|2
--> 14|2
--> 15|2
--> 16|2
--> 17|2
--> 18|2
--> 19|2
create function wipe() returns trigger language plpgsql as $$ begin delete from q where a = old.a + 1; return old; end $$;
create trigger w before delete on q2 for each row execute function wipe();
delete from q where a > 5;
--> ERROR 27000: tuple to be updated was already modified by an operation triggered by the current command
select a, b from q order by 1;
--> 10|2
--> 11|2
--> 12|2
--> 13|2
--> 14|2
--> 15|2
--> 16|2
--> 17|2
--> 18|2
--> 19|2
drop table p;
drop table q;
drop function ch();
drop function wipe();
drop function ok(int);
create table r (a int primary key);
insert into r values (1), (2), (3), (12);
create table c (a int references r on update cascade on delete cascade, b int) partition by range (a);
create table c1 partition of c for values from (0) to (10);
create table c2 partition of c for values from (10) to (40);
create function ch() returns trigger language plpgsql as $$ begin raise notice '% % %', tg_table_name, tg_op, new; new.b := new.b + 1; return new; end $$;
create trigger t before insert or update on c1 for each row execute function ch();
create trigger t before insert or update on c2 for each row execute function ch();
insert into c values (1, 0), (2, 0), (3, 0), (1, 10), (12, 0);
--> NOTICE: c1 INSERT (1,0)
--> NOTICE: c1 INSERT (2,0)
--> NOTICE: c1 INSERT (3,0)
--> NOTICE: c1 INSERT (1,10)
--> NOTICE: c2 INSERT (12,0)
update r set a = a + 20 where a < 10;
--> NOTICE: c1 UPDATE (21,1)
--> NOTICE: c2 INSERT (21,2)
--> NOTICE: c1 UPDATE (21,11)
--> NOTICE: c2 INSERT (21,12)
--> NOTICE: c1 UPDATE (22,1)
--> NOTICE: c2 INSERT (22,2)
--> NOTICE: c1 UPDATE (23,1)
--> NOTICE: c2 INSERT (23,2)
select tableoid::regclass, * from c order by 2, 3;
--> c2|12|1
--> c2|21|3
--> c2|21|13
--> c2|22|3
--> c2|23|3
update r set a = 5 where a = 21;
--> NOTICE: c2 UPDATE (5,3)
--> NOTICE: c1 INSERT (5,4)
--> NOTICE: c2 UPDATE (5,13)
--> NOTICE: c1 INSERT (5,14)
select tableoid::regclass, * from c order by 2, 3;
--> c1|5|5
--> c1|5|15
--> c2|12|1
--> c2|22|3
--> c2|23|3
create table p (a int, b int) partition by range (a);
create table p1 partition of p for values from (0) to (10);
create table p2 partition of p for values from (10) to (1000);
create trigger t before insert or update on p1 for each row execute function ch();
create trigger t before insert or update on p2 for each row execute function ch();
insert into p values (1, 0), (2, 0), (3, 0);
--> NOTICE: p1 INSERT (1,0)
--> NOTICE: p1 INSERT (2,0)
--> NOTICE: p1 INSERT (3,0)
insert into p select a + 10, b from p;
--> NOTICE: p2 INSERT (11,1)
--> NOTICE: p2 INSERT (12,1)
--> NOTICE: p2 INSERT (13,1)
insert into p select a + 100, b from p returning *;
--> NOTICE: p2 INSERT (101,1)
--> NOTICE: p2 INSERT (102,1)
--> NOTICE: p2 INSERT (103,1)
--> NOTICE: p2 INSERT (111,2)
--> NOTICE: p2 INSERT (112,2)
--> NOTICE: p2 INSERT (113,2)
--> 101|2
--> 102|2
--> 103|2
--> 111|3
--> 112|3
--> 113|3
select * from p order by 1;
--> 1|1
--> 2|1
--> 3|1
--> 11|2
--> 12|2
--> 13|2
--> 101|2
--> 102|2
--> 103|2
--> 111|3
--> 112|3
--> 113|3
update p set a = a + 20 from (values (1), (2), (3)) v(x) where v.x <> 100 and p.a < 10;
--> NOTICE: p1 UPDATE (21,1)
--> NOTICE: p2 INSERT (21,2)
--> NOTICE: p1 UPDATE (22,1)
--> NOTICE: p2 INSERT (22,2)
--> NOTICE: p1 UPDATE (23,1)
--> NOTICE: p2 INSERT (23,2)
select * from p order by 1;
--> 11|2
--> 12|2
--> 13|2
--> 21|3
--> 22|3
--> 23|3
--> 101|2
--> 102|2
--> 103|2
--> 111|3
--> 112|3
--> 113|3
create function mv() returns trigger language plpgsql as $$ begin new.a := new.a + 30; return new; end $$;
create trigger a before update on p2 for each row execute function mv();
create trigger a before update on p1 for each row execute function mv();
truncate p; insert into p values (1, 0), (2, 0), (3, 0), (11, 0);
--> NOTICE: p1 INSERT (1,0)
--> NOTICE: p1 INSERT (2,0)
--> NOTICE: p1 INSERT (3,0)
--> NOTICE: p2 INSERT (11,0)
update p set b = 7;
--> NOTICE: p1 UPDATE (31,7)
--> NOTICE: p2 INSERT (31,8)
--> NOTICE: p1 UPDATE (32,7)
--> NOTICE: p2 INSERT (32,8)
--> NOTICE: p1 UPDATE (33,7)
--> NOTICE: p2 INSERT (33,8)
--> NOTICE: p2 UPDATE (41,7)
select * from p order by 1;
--> 31|9
--> 32|9
--> 33|9
--> 41|8
insert into p values (1, 0) returning *;
--> NOTICE: p1 INSERT (1,0)
--> 1|1
with u as (update p set b = 9 where a = 1 returning *) select * from u;
--> NOTICE: p1 UPDATE (31,9)
--> NOTICE: p2 INSERT (31,10)
--> 31|11
select * from p order by 1;
--> 31|9
--> 31|11
--> 32|9
--> 33|9
--> 41|8
drop table c;
drop table r;
drop table p;
drop function ch();
drop function mv();
create table r (a text, b int, c int) partition by range (a, b);
create table ra partition of r for values from ('a', 0) to ('a', 100);
create table rb partition of r for values from ('b', 0) to ('b', 100) partition by range (c);
create table rb1 partition of rb for values from (0) to (10);
create table rb2 partition of rb for values from (10) to (20);
insert into r values ('b', 1, 1), ('b', 2, 12), ('a', 1, 1);
update rb set a = 'a';
--> ERROR 23514: new row for relation "rb" violates partition constraint
update rb set a = 'a' where c = 1;
--> ERROR 23514: new row for relation "rb" violates partition constraint
update rb set a = 'a', c = 11 where c = 1;
--> ERROR 23514: new row for relation "rb" violates partition constraint
insert into rb values ('a', 1, 1);
--> ERROR 23514: new row for relation "rb" violates partition constraint
insert into rb1 values ('a', 1, 1);
--> ERROR 23514: new row for relation "rb1" violates partition constraint
update rb1 set a = 'a';
--> ERROR 23514: new row for relation "rb1" violates partition constraint
update rb1 set c = 11;
--> ERROR 23514: new row for relation "rb1" violates partition constraint
update rb1 set c = 11, a = 'a';
--> ERROR 23514: new row for relation "rb1" violates partition constraint
update rb set c = 11 where c = 1;
update rb2 set c = 1 where c = 11;
--> ERROR 23514: new row for relation "rb2" violates partition constraint
update rb set b = 1000;
--> ERROR 23514: new row for relation "rb" violates partition constraint
update rb set c = 1000;
--> ERROR 23514: no partition of relation "rb" found for row
update r set c = 1000 where a = 'b';
--> ERROR 23514: no partition of relation "rb" found for row
update r set b = 1000;
--> ERROR 23514: no partition of relation "r" found for row
insert into r values ('b', 1, 1000);
--> ERROR 23514: no partition of relation "rb" found for row
insert into rb values ('b', 1, 1000);
--> ERROR 23514: no partition of relation "rb" found for row
insert into rb values ('b', 1000, 1);
--> ERROR 23514: new row for relation "rb" violates partition constraint
insert into r values ('b', 1000, 1);
--> ERROR 23514: no partition of relation "r" found for row
select tableoid::regclass, * from r order by 2, 3, 4;
--> ra|a|1|1
--> rb2|b|1|11
--> rb2|b|2|12
merge into rb using (values (1)) v(x) on true when matched then update set a = 'a';
--> ERROR 23514: new row for relation "rb" violates partition constraint
merge into rb using (values (1)) v(x) on false when not matched then insert values ('a', 1, 1);
--> ERROR 23514: new row for relation "rb" violates partition constraint
update r set a = 'a' where a = 'b' returning tableoid::regclass, *;
--> ra|a|2|12
--> ra|a|1|11
create temp table s (a text, b int, c int);
insert into s values ('b', 5, 5), ('a', 5, 5);
insert into rb select * from s;
--> ERROR 23514: new row for relation "rb" violates partition constraint
select tableoid::regclass, * from r order by 2, 3, 4;
--> ra|a|1|1
--> ra|a|1|11
--> ra|a|2|12
create table t2 (like r);
insert into rb values ('b', 7, 7) on conflict do nothing;
insert into rb values ('a', 7, 7) on conflict do nothing;
--> ERROR 23514: new row for relation "rb" violates partition constraint
create function ch() returns trigger language plpgsql as $$ begin new.a := 'a'; return new; end $$;
create trigger t before insert or update on rb1 for each row execute function ch();
update rb set b = 9 where b = 7;
--> ERROR 23514: new row for relation "rb" violates partition constraint
select tableoid::regclass, * from r order by 2, 3, 4;
--> ra|a|1|1
--> ra|a|1|11
--> ra|a|2|12
--> rb1|b|7|7
-- A trigger runs for the rows that an UPDATE moves, and it does not come to them again.
create table m (id int, n int) partition by range (n);
create table m1 partition of m for values from (0) to (10);
create table m2 partition of m for values from (10) to (20);
create table m3 partition of m for values from (20) to (100) partition by list (n);
create table m31 partition of m3 for values in (21, 22);
create table m32 partition of m3 default;
insert into m values (1, 1), (2, 2), (3, 11);
create function same() returns trigger language plpgsql as $$ begin return new; end $$;
create trigger same before insert on m for each row execute function same();
update m set n = 15 returning *;
--> 1|15
--> 2|15
--> 3|15
with u as (update m set n = n + id + 5 returning tableoid::regclass part, *) select * from u order by id;
--> m31|1|21
--> m31|2|22
--> m32|3|23
select tableoid::regclass, * from m order by id;
--> m31|1|21
--> m31|2|22
--> m32|3|23
update m3 set n = n + 1 returning tableoid::regclass, *;
--> m31|1|22
--> m32|2|23
--> m32|3|24
update m set n = 5 from (values (1), (3)) v(id) where v.id = m.id returning tableoid::regclass, m.*;
--> m1|1|5
--> m1|3|5
merge into m using (values (1), (2)) v(id) on v.id = m.id when matched then update set n = 30 + m.id;
select tableoid::regclass, * from m order by id;
--> m32|1|31
--> m32|2|32
--> m1|3|5
