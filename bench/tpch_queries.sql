-- Each query asks what the one of TPC-H with the same number asks.

-- 1. What was sold until a day, for each flag and status.
SELECT i_flag, o_status, sum(i_count), sum(i_price), sum(i_price * (1 - i_discount)),
  avg(i_count), avg(i_discount), count(*)
FROM item JOIN orders USING (o_id)
WHERE i_shipped <= DATE '1998-09-01'
GROUP BY 1, 2
ORDER BY 1, 2;

-- 2. The cheapest suppliers in a region for some products.
SELECT s_balance, s_name, n_name, p.p_id
FROM product p, supplier s, stock st, nation n, region r
WHERE p.p_id = st.p_id AND s.s_id = st.s_id AND p_size = 14 AND p_kind LIKE '%brass'
  AND s.n_id = n.n_id AND n.r_id = r.r_id AND r_name = 'east'
  AND st_cost = (
    SELECT min(st_cost) FROM stock st, supplier s, nation n, region r
    WHERE p.p_id = st.p_id AND s.s_id = st.s_id AND s.n_id = n.n_id AND n.r_id = r.r_id
      AND r_name = 'east'
  )
ORDER BY 1 DESC, 3, 2, 4
LIMIT 100;

-- 3. The largest orders that are not shipped yet.
SELECT i.o_id, sum(i_price * (1 - i_discount)) AS revenue, o_day
FROM customer c, orders o, item i
WHERE c_segment = 'houses' AND c.c_id = o.c_id AND i.o_id = o.o_id
  AND o_day < DATE '1995-03-15' AND i_shipped > DATE '1995-03-15'
GROUP BY i.o_id, o_day
ORDER BY 2 DESC, 3, 1
LIMIT 10;

-- 4. The orders of three months with something late.
SELECT o_priority, count(*)
FROM orders
WHERE o_day >= DATE '1993-07-01' AND o_day < DATE '1993-10-01'
  AND EXISTS (SELECT 1 FROM item WHERE item.o_id = orders.o_id AND i_due < i_arrived)
GROUP BY 1
ORDER BY 1;

-- 5. What suppliers have sold in their own nation.
SELECT n_name, sum(i_price * (1 - i_discount)) AS revenue
FROM customer c, orders o, item i, supplier s, nation n, region r
WHERE c.c_id = o.c_id AND i.o_id = o.o_id AND i.s_id = s.s_id AND c.n_id = s.n_id
  AND s.n_id = n.n_id AND n.r_id = r.r_id AND r_name = 'west'
  AND o_day >= DATE '1994-01-01' AND o_day < DATE '1995-01-01'
GROUP BY 1
ORDER BY 2 DESC;

-- 6. What some discounts have cost in a year.
SELECT sum(i_price * i_discount)
FROM item
WHERE i_shipped >= DATE '1994-01-01' AND i_shipped < DATE '1995-01-01'
  AND i_discount BETWEEN 0.05 AND 0.07 AND i_count < 24;

-- 7. What two nations have sold to each other.
SELECT a, b, y, sum(v)
FROM (
  SELECT n1.n_name AS a, n2.n_name AS b, extract(year FROM i_shipped) AS y,
    i_price * (1 - i_discount) AS v
  FROM supplier s, item i, orders o, customer c, nation n1, nation n2
  WHERE s.s_id = i.s_id AND o.o_id = i.o_id AND c.c_id = o.c_id AND s.n_id = n1.n_id
    AND c.n_id = n2.n_id AND i_shipped BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
    AND ((n1.n_name = 'nation 3' AND n2.n_name = 'nation 8')
      OR (n1.n_name = 'nation 8' AND n2.n_name = 'nation 3'))
) q
GROUP BY 1, 2, 3
ORDER BY 1, 2, 3;

-- 8. The share of a nation in a market.
SELECT y, sum(CASE WHEN nat = 'nation 4' THEN v ELSE 0 END) / sum(v)
FROM (
  SELECT extract(year FROM o_day) AS y, i_price * (1 - i_discount) AS v, n2.n_name AS nat
  FROM product p, supplier s, item i, orders o, customer c, nation n1, nation n2, region r
  WHERE p.p_id = i.p_id AND s.s_id = i.s_id AND i.o_id = o.o_id AND o.c_id = c.c_id
    AND c.n_id = n1.n_id AND n1.r_id = r.r_id AND r_name = 'north' AND s.n_id = n2.n_id
    AND o_day BETWEEN DATE '1995-01-01' AND DATE '1996-12-31' AND p_kind = 'large steel'
) q
GROUP BY 1
ORDER BY 1;

-- 9. The profit with some products, for each nation and year.
SELECT nat, y, sum(v)
FROM (
  SELECT n_name AS nat, extract(year FROM o_day) AS y,
    i_price * (1 - i_discount) - st_cost * i_count AS v
  FROM product p, supplier s, item i, stock st, orders o, nation n
  WHERE s.s_id = i.s_id AND st.s_id = i.s_id AND st.p_id = i.p_id AND p.p_id = i.p_id
    AND o.o_id = i.o_id AND s.n_id = n.n_id AND p_name LIKE '%green%'
) q
GROUP BY 1, 2
ORDER BY 1, 2 DESC;

-- 10. The customers who have sent back the most.
SELECT c.c_id, c_name, sum(i_price * (1 - i_discount)) AS revenue, c_balance, n_name
FROM customer c, orders o, item i, nation n
WHERE c.c_id = o.c_id AND i.o_id = o.o_id AND i_flag = 'R' AND c.n_id = n.n_id
  AND o_day >= DATE '1993-10-01' AND o_day < DATE '1994-01-01'
GROUP BY c.c_id, c_name, c_balance, n_name
ORDER BY 3 DESC, 1
LIMIT 20;

-- 11. The products that are a large part of the stock of a nation.
SELECT p_id, sum(st_cost * st_count) AS v
FROM stock st, supplier s, nation n
WHERE st.s_id = s.s_id AND s.n_id = n.n_id AND n_name = 'nation 7'
GROUP BY 1
HAVING sum(st_cost * st_count) > (
  SELECT sum(st_cost * st_count) * 0.0001 FROM stock st, supplier s, nation n
  WHERE st.s_id = s.s_id AND s.n_id = n.n_id AND n_name = 'nation 7'
)
ORDER BY 2 DESC, 1;

-- 12. Late items by the way they were shipped, urgent ones and others.
SELECT i_mode, sum(CASE WHEN o_priority IN ('1 level', '2 level') THEN 1 ELSE 0 END),
  sum(CASE WHEN o_priority NOT IN ('1 level', '2 level') THEN 1 ELSE 0 END)
FROM orders o, item i
WHERE o.o_id = i.o_id AND i_mode IN ('mail', 'ship') AND i_due < i_arrived
  AND i_shipped < i_due AND i_arrived >= DATE '1994-01-01' AND i_arrived < DATE '1995-01-01'
GROUP BY 1
ORDER BY 1;

-- 13. How many customers have how many orders.
SELECT n, count(*)
FROM (
  SELECT c.c_id, count(o_id) AS n
  FROM customer c LEFT JOIN orders o ON c.c_id = o.c_id AND o_priority <> '3 level'
  GROUP BY 1
) q
GROUP BY 1
ORDER BY 2 DESC, 1 DESC;

-- 14. The share of some products in a month.
SELECT 100 * sum(CASE WHEN p_kind LIKE 'small%' THEN i_price * (1 - i_discount) ELSE 0 END)
  / sum(i_price * (1 - i_discount))
FROM item i, product p
WHERE i.p_id = p.p_id AND i_shipped >= DATE '1995-09-01' AND i_shipped < DATE '1995-10-01';

-- 15. The best supplier of three months.
WITH revenue AS (
  SELECT s_id, sum(i_price * (1 - i_discount)) AS total
  FROM item
  WHERE i_shipped >= DATE '1996-01-01' AND i_shipped < DATE '1996-04-01'
  GROUP BY 1
)
SELECT s.s_id, s_name, total
FROM supplier s, revenue r
WHERE s.s_id = r.s_id AND total = (SELECT max(total) FROM revenue)
ORDER BY 1;

-- 16. How many suppliers there are for kinds of products.
SELECT p_brand, p_kind, p_size, count(DISTINCT st.s_id)
FROM stock st, product p
WHERE p.p_id = st.p_id AND p_brand <> 'brand 5' AND p_kind NOT LIKE 'medium%'
  AND p_size IN (49, 14, 23, 45, 19, 3, 36, 9)
  AND st.s_id NOT IN (SELECT s_id FROM supplier WHERE s_name LIKE '%99%')
GROUP BY 1, 2, 3
ORDER BY 4 DESC, 1, 2, 3
LIMIT 50;

-- 17. What small orders of some products bring in a year.
SELECT sum(i_price) / 7.0
FROM item i, product p
WHERE p.p_id = i.p_id AND p_brand = 'brand 3' AND p_kind = 'medium tin'
  AND i_count < (SELECT 0.6 * avg(i_count) FROM item WHERE item.p_id = p.p_id);

-- 18. The customers with large orders.
SELECT c_name, c.c_id, o.o_id, o_day, o_total, sum(i_count)
FROM customer c, orders o, item i
WHERE o.o_id IN (SELECT o_id FROM item GROUP BY o_id HAVING sum(i_count) > 202)
  AND c.c_id = o.c_id AND o.o_id = i.o_id
GROUP BY 1, 2, 3, 4, 5
ORDER BY 5 DESC, 4, 3
LIMIT 100;

-- 19. What three groups of products have brought.
SELECT sum(i_price * (1 - i_discount))
FROM item i, product p
WHERE (p.p_id = i.p_id AND p_brand = 'brand 12' AND i_count BETWEEN 1 AND 11
    AND p_size BETWEEN 1 AND 5)
  OR (p.p_id = i.p_id AND p_brand = 'brand 23' AND i_count BETWEEN 10 AND 20
    AND p_size BETWEEN 1 AND 10)
  OR (p.p_id = i.p_id AND p_brand = 'brand 4' AND i_count BETWEEN 20 AND 30
    AND p_size BETWEEN 1 AND 15);

-- 20. The suppliers with more of some products than they need.
SELECT s_name
FROM supplier s, nation n
WHERE s.s_id IN (
    SELECT s_id FROM stock st
    WHERE p_id IN (SELECT p_id FROM product WHERE p_name LIKE 'green%')
      AND st_count > (
        SELECT 0.5 * sum(i_count) FROM item i
        WHERE i.p_id = st.p_id AND i.s_id = st.s_id
          AND i_shipped >= DATE '1994-01-01' AND i_shipped < DATE '1995-01-01'
      )
  )
  AND s.n_id = n.n_id AND n_name = 'nation 9'
ORDER BY 1;

-- 21. The suppliers who alone kept an order waiting.
SELECT s_name, count(*)
FROM supplier s, item i1, orders o, nation n
WHERE s.s_id = i1.s_id AND o.o_id = i1.o_id AND o_status = 'F' AND i1.i_arrived > i1.i_due
  AND EXISTS (SELECT 1 FROM item i2 WHERE i2.o_id = i1.o_id AND i2.s_id <> i1.s_id)
  AND NOT EXISTS (
    SELECT 1 FROM item i3
    WHERE i3.o_id = i1.o_id AND i3.s_id <> i1.s_id AND i3.i_arrived > i3.i_due
  )
  AND s.n_id = n.n_id AND n_name = 'nation 11'
GROUP BY 1
ORDER BY 2 DESC, 1
LIMIT 100;

-- 22. The customers with money and without orders.
SELECT c_segment, count(*), sum(c_balance)
FROM customer c
WHERE c_balance > (SELECT avg(c_balance) FROM customer WHERE c_balance > 0)
  AND NOT EXISTS (SELECT 1 FROM orders o WHERE o.c_id = c.c_id)
GROUP BY 1
ORDER BY 1;
