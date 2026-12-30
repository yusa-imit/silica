create table p (a int, b int, primary key (a, b), c int unique);
insert into p values (1,1,1),(2,2,2);
create table c (id int, x int, y int, z int references p (c) match full, foreign key (x, y) references p match full on delete set null (x) on update cascade);
insert into c values (1, null, null, null);
insert into c values (1, 1, 1, 1), (2,2,2,2);
insert into c values (1, 1, null, null);
--> ERROR 23503: insert or update on table "c" violates foreign key constraint "c_x_y_fkey"
insert into c values (1, 1, 5, null);
--> ERROR 23503: insert or update on table "c" violates foreign key constraint "c_x_y_fkey"
update c set x = null where id = 2;
--> ERROR 23503: insert or update on table "c" violates foreign key constraint "c_x_y_fkey"
update c set z = null;
delete from p where a = 1;
--> ERROR 23503: insert or update on table "c" violates foreign key constraint "c_x_y_fkey"
update p set a = 7 where a = 2;
select * from c order by id, x;
--> 1|1|1|NULL
--> 1|NULL|NULL|NULL
--> 2|7|2|NULL
select pg_get_constraintdef(oid), confmatchtype from pg_constraint where conrelid = 'c'::regclass order by 1;
--> FOREIGN KEY (x, y) REFERENCES p(a, b) MATCH FULL ON UPDATE CASCADE ON DELETE SET NULL (x)|f
--> FOREIGN KEY (z) REFERENCES p(c) MATCH FULL|f
select constraint_name, match_option from information_schema.referential_constraints order by 1;
--> c_x_y_fkey|FULL
--> c_z_fkey|FULL
create table d (x int, y int);
insert into d values (1, null);
alter table d add foreign key (x, y) references p match full;
--> ERROR 23503: insert or update on table "d" violates foreign key constraint "d_x_y_fkey"
alter table d add foreign key (x, y) references p match simple;
create table e (x int, y int, foreign key (x, y) references p match partial);
--> ERROR 0A000: MATCH PARTIAL not yet implemented
create table g (x int, y int, foreign key (x, y) references p match full on delete set null deferrable initially deferred);
begin;
insert into g values (7, null);
commit;
--> ERROR 23503: insert or update on table "g" violates foreign key constraint "g_x_y_fkey"
begin;
insert into g values (7, null);
update g set y = 2;
commit;
select * from g;
--> 7|2
delete from p where a = 7;
--> ERROR 23503: insert or update on table "c" violates foreign key constraint "c_x_y_fkey"
select * from g;
--> 7|2
create table h (x int, y int);
create index on h (x, y);
insert into h values (null, 1);
alter table h add constraint k foreign key (x, y) references p match full not valid deferrable initially deferred;
alter table h validate constraint k;
--> ERROR 23503: insert or update on table "h" violates foreign key constraint "k"
begin;
insert into h values (null, 2);
commit;
--> ERROR 23503: insert or update on table "h" violates foreign key constraint "k"
begin;
insert into h values (null, 2);
delete from h;
commit;
insert into h values (null, null);
alter table h validate constraint k;
