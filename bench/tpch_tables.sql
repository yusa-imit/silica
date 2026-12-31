-- 30,000 orders with 120,000 items. The numbers look random and are the same each time.

CREATE TABLE region (r_id INT PRIMARY KEY, r_name TEXT NOT NULL);
CREATE TABLE nation (
  n_id INT PRIMARY KEY, n_name TEXT NOT NULL, r_id INT NOT NULL REFERENCES region
);
CREATE TABLE supplier (
  s_id INT PRIMARY KEY, s_name TEXT NOT NULL, n_id INT NOT NULL REFERENCES nation,
  s_balance NUMERIC(12, 2) NOT NULL
);
CREATE TABLE customer (
  c_id INT PRIMARY KEY, c_name TEXT NOT NULL, n_id INT NOT NULL REFERENCES nation,
  c_segment TEXT NOT NULL, c_balance NUMERIC(12, 2) NOT NULL
);
CREATE TABLE product (
  p_id INT PRIMARY KEY, p_name TEXT NOT NULL, p_brand TEXT NOT NULL, p_kind TEXT NOT NULL,
  p_size INT NOT NULL, p_price NUMERIC(12, 2) NOT NULL
);
CREATE TABLE stock (
  p_id INT NOT NULL REFERENCES product, s_id INT NOT NULL REFERENCES supplier,
  st_count INT NOT NULL, st_cost NUMERIC(12, 2) NOT NULL, PRIMARY KEY (p_id, s_id)
);
CREATE TABLE orders (
  o_id INT PRIMARY KEY, c_id INT NOT NULL REFERENCES customer, o_status TEXT NOT NULL,
  o_total NUMERIC(12, 2) NOT NULL, o_day DATE NOT NULL, o_priority TEXT NOT NULL
);
CREATE TABLE item (
  o_id INT NOT NULL REFERENCES orders, i_line INT NOT NULL, p_id INT NOT NULL,
  s_id INT NOT NULL, i_count INT NOT NULL, i_price NUMERIC(12, 2) NOT NULL,
  i_discount NUMERIC(4, 2) NOT NULL, i_tax NUMERIC(4, 2) NOT NULL, i_flag TEXT NOT NULL,
  i_shipped DATE NOT NULL, i_due DATE NOT NULL, i_arrived DATE NOT NULL, i_mode TEXT NOT NULL,
  PRIMARY KEY (o_id, i_line)
);

INSERT INTO region
SELECT i, (ARRAY['north', 'south', 'east', 'west', 'middle'])[i] FROM generate_series(1, 5) i;

INSERT INTO nation SELECT i, 'nation ' || i, i % 5 + 1 FROM generate_series(1, 25) i;

INSERT INTO supplier
SELECT i, 'supplier ' || i, i * 7 % 25 + 1, (i * 7919 % 1000000) / 100.0 - 1000
FROM generate_series(1, 200) i;

INSERT INTO customer
SELECT i, 'customer ' || i, i * 11 % 25 + 1,
  (ARRAY['cars', 'houses', 'food', 'tools', 'books'])[i * 13 % 5 + 1],
  (i::BIGINT * 104729 % 1100000) / 100.0 - 1000
FROM generate_series(1, 3000) i;

INSERT INTO product
SELECT i,
  (ARRAY['green', 'red', 'blue', 'white', 'black'])[i * 3 % 5 + 1] || ' thing ' || i,
  'brand ' || i * 17 % 25,
  (ARRAY['small', 'medium', 'large'])[i % 3 + 1] || ' ' ||
    (ARRAY['steel', 'brass', 'tin', 'copper'])[i * 5 % 4 + 1],
  i * 31 % 50 + 1, 900 + i % 1000 / 10.0
FROM generate_series(1, 4000) i;

INSERT INTO stock
SELECT p, (p + s * 50 + p / 200) % 200 + 1, (p * 37 + s * 101) % 9999 + 1,
  ((p * 71 + s * 997) % 100000) / 100.0 + 1
FROM generate_series(1, 4000) p, generate_series(0, 3) s;

INSERT INTO orders
SELECT i, i * 7919 % 3000 / 3 * 3 + 1, (ARRAY['F', 'O', 'P'])[i % 3 + 1], 0,
  DATE '1992-01-01' + (i::BIGINT * 104729 % 2400)::INT, (i * 3 % 5 + 1) || ' level'
FROM generate_series(1, 30000) i;

INSERT INTO item
SELECT o_id, l, p, (p + (o_id + l) % 4 * 50 + p / 200) % 200 + 1, n,
  n * (900 + (o_id * 31 + l * 977) % 1000 / 10.0), (o_id + l) % 11 / 100.0,
  (o_id * 3 + l) % 9 / 100.0, (ARRAY['A', 'N', 'R'])[(o_id + l) % 3 + 1],
  o_day + (o_id * 7 + l * 13) % 121 + 1, o_day + (o_id * 5 + l * 11) % 61 + 30,
  o_day + (o_id * 7 + l * 13) % 121 + 1 + (o_id + l) % 30 + 1,
  (ARRAY['air', 'rail', 'ship', 'truck', 'mail', 'car', 'foot'])[(o_id * 3 + l) % 7 + 1]
FROM orders, generate_series(1, 7) l,
  LATERAL (SELECT (o_id * 31 + l * 977) % 4000 + 1, (o_id * 13 + l * 7) % 50 + 1) q (p, n)
WHERE l <= o_id % 7 + 1;

UPDATE orders SET o_total = (
  SELECT sum(i_price * (1 - i_discount) * (1 + i_tax)) FROM item WHERE item.o_id = orders.o_id
);

CREATE INDEX ON orders (c_id);
CREATE INDEX ON orders (o_day);
CREATE INDEX ON item (p_id, s_id);
CREATE INDEX ON item (i_shipped);
CREATE INDEX ON customer (n_id);
CREATE INDEX ON supplier (n_id);
CREATE INDEX ON stock (s_id);
ANALYZE;
