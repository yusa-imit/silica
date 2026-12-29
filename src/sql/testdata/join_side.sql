CREATE TABLE few (id INTEGER, k INTEGER, w TEXT);
INSERT INTO few VALUES (1, 7, 'a'), (2, 7, 'b'), (3, NULL, 'c'), (4, 99999, 'd'), (5, 40, 'e');
CREATE TABLE middle (id INTEGER, k INTEGER, w TEXT);
INSERT INTO middle SELECT i, CASE WHEN i % 11 > 0 THEN i % 700 END, 'middle ' || i % 13 FROM generate_series(1, 1100) i;
CREATE TABLE many (id INTEGER, k INTEGER, w TEXT);
INSERT INTO many SELECT i, CASE WHEN i % 17 > 0 THEN i % 1000 END, 'many ' || i % 7 FROM generate_series(1, 2500) i;
CREATE TABLE none (id INTEGER, k INTEGER, w TEXT);
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a JOIN many b ON a.k = b.k;
--> 8|8|8|19|7122|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a LEFT JOIN many b ON a.k = b.k;
--> 10|10|8|26|7122|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a RIGHT JOIN many b ON a.k = b.k;
--> 2503|8|2503|19|3129271|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a FULL JOIN many b ON a.k = b.k;
--> 2505|10|2503|26|3129271|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a JOIN few b ON a.k = b.k;
--> 8|8|8|7122|19|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a LEFT JOIN few b ON a.k = b.k;
--> 2503|2503|8|3129271|19|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a RIGHT JOIN few b ON a.k = b.k;
--> 10|8|10|7122|26|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a FULL JOIN few b ON a.k = b.k;
--> 2505|2503|10|3129271|26|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM middle a JOIN many b ON a.k = b.k;
--> 2650|2650|2650|1448916|3209716|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM middle a LEFT JOIN many b ON a.k = b.k;
--> 2750|2750|2650|1504466|3209716|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM middle a RIGHT JOIN many b ON a.k = b.k;
--> 3422|2650|3422|1448916|4231778|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM middle a FULL JOIN many b ON a.k = b.k;
--> 3522|2750|3422|1504466|4231778|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a JOIN middle b ON a.k = b.k;
--> 2650|2650|2650|3209716|1448916|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a LEFT JOIN middle b ON a.k = b.k;
--> 3422|3422|2650|4231778|1448916|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a RIGHT JOIN middle b ON a.k = b.k;
--> 2750|2650|2750|3209716|1504466|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a FULL JOIN middle b ON a.k = b.k;
--> 3522|3422|2750|4231778|1504466|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM none a JOIN many b ON a.k = b.k;
--> 0|0|0|NULL|NULL|NULL
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM none a LEFT JOIN many b ON a.k = b.k;
--> 0|0|0|NULL|NULL|NULL
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM none a RIGHT JOIN many b ON a.k = b.k;
--> 2500|0|2500|NULL|3126250|NULL
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM none a FULL JOIN many b ON a.k = b.k;
--> 2500|0|2500|NULL|3126250|NULL
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a JOIN none b ON a.k = b.k;
--> 0|0|0|NULL|NULL|NULL
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a LEFT JOIN none b ON a.k = b.k;
--> 2500|2500|0|3126250|NULL|NULL
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a RIGHT JOIN none b ON a.k = b.k;
--> 0|0|0|NULL|NULL|NULL
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a FULL JOIN none b ON a.k = b.k;
--> 2500|2500|0|3126250|NULL|NULL
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a JOIN many b ON a.k = b.k AND a.id % 5 < b.id % 7;
--> 6|6|6|16|7108|14442
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a LEFT JOIN many b ON a.k = b.k AND a.id % 5 < b.id % 7;
--> 8|8|6|23|7108|14442
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a RIGHT JOIN many b ON a.k = b.k AND a.id % 5 < b.id % 7;
--> 2502|6|2502|16|3129264|14442
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a JOIN many b ON a.k + 1 = b.k;
--> 9|9|9|24|9171|24687
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a JOIN few b ON a.k = b.k AND a.id % 5 < b.id % 7;
--> 2|2|2|1080|10|5400
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a LEFT JOIN few b ON a.k = b.k AND a.id % 5 < b.id % 7;
--> 2500|2500|2|3126250|10|5400
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a RIGHT JOIN few b ON a.k = b.k AND a.id % 5 < b.id % 7;
--> 6|2|6|1080|20|5400
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a JOIN few b ON a.k + 1 = b.k;
--> 7|7|7|5141|21|18621
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM middle a JOIN many b ON a.k = b.k AND a.id % 5 < b.id % 7;
--> 1515|1515|1515|831338|1852738|1028869106
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM middle a LEFT JOIN many b ON a.k = b.k AND a.id % 5 < b.id % 7;
--> 1823|1823|1515|1001270|1852738|1028869106
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM middle a RIGHT JOIN many b ON a.k = b.k AND a.id % 5 < b.id % 7;
--> 3027|1515|3027|831338|3769548|1028869106
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM middle a JOIN many b ON a.k + 1 = b.k;
--> 2651|2651|2651|1449150|3210901|1776021776
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a JOIN middle b ON a.k = b.k AND a.id % 5 < b.id % 7;
--> 1495|1495|1495|1814362|817162|1001644124
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a LEFT JOIN middle b ON a.k = b.k AND a.id % 5 < b.id % 7;
--> 3015|3015|1495|3746152|817162|1001644124
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a RIGHT JOIN middle b ON a.k = b.k AND a.id % 5 < b.id % 7;
--> 2026|1495|2026|1814362|1109386|1001644124
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a JOIN middle b ON a.k + 1 = b.k;
--> 2648|2648|2648|3207267|1447715|1773739310
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a JOIN many b ON a.k < b.k;
--> 6903|6903|6903|18191|8665542|22885967
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a LEFT JOIN many b ON a.k < b.k;
--> 6905|6905|6903|18198|8665542|22885967
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a RIGHT JOIN many b ON a.k < b.k;
--> 7071|6903|7071|18191|8871543|22885967
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a, many b;
--> 12500|12500|12500|37500|15631250|46893750
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a JOIN few b ON a.k < b.k;
--> 2501|2501|2501|3092632|10026|12395458
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a LEFT JOIN few b ON a.k < b.k;
--> 2648|2648|2501|3277558|10026|12395458
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a RIGHT JOIN few b ON a.k < b.k;
--> 2502|2501|2502|3092632|10029|12395458
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a, few b;
--> 12500|12500|12500|15631250|37500|46893750
SELECT * FROM few a JOIN many b ON a.k = b.k ORDER BY a.id, b.id;
--> 1|7|a|7|7|many 0
--> 1|7|a|1007|7|many 6
--> 1|7|a|2007|7|many 5
--> 2|7|b|7|7|many 0
--> 2|7|b|1007|7|many 6
--> 2|7|b|2007|7|many 5
--> 5|40|e|40|40|many 5
--> 5|40|e|1040|40|many 4
SELECT * FROM few a LEFT JOIN many b ON a.k = b.k AND b.id < 2000 ORDER BY a.id, b.id;
--> 1|7|a|7|7|many 0
--> 1|7|a|1007|7|many 6
--> 2|7|b|7|7|many 0
--> 2|7|b|1007|7|many 6
--> 3|NULL|c|NULL|NULL|NULL
--> 4|99999|d|NULL|NULL|NULL
--> 5|40|e|40|40|many 5
--> 5|40|e|1040|40|many 4
SELECT * FROM many b RIGHT JOIN few a USING (k) ORDER BY a.id, b.id;
--> 7|7|many 0|1|a
--> 7|1007|many 6|1|a
--> 7|2007|many 5|1|a
--> 7|7|many 0|2|b
--> 7|1007|many 6|2|b
--> 7|2007|many 5|2|b
--> NULL|NULL|NULL|3|c
--> 99999|NULL|NULL|4|d
--> 40|40|many 5|5|e
--> 40|1040|many 4|5|e
SELECT count(*), count(DISTINCT k), sum(k) FROM few FULL JOIN many USING (k);
--> 2505|1001|1158344
SELECT count(*), sum(a.id), sum(b.id), sum(c.id) FROM few a JOIN many b ON a.k = b.k JOIN middle c ON c.k = b.k;
--> 16|38|14244|5844
SELECT count(*), sum(a.id), sum(b.id), sum(c.id) FROM few a JOIN middle c ON c.id > a.id JOIN many b ON c.k = b.k;
--> 13208|39597|16006484|7244484
SELECT count(*), count(c.id) FROM few a LEFT JOIN (many b JOIN middle c ON c.k = b.k) ON a.k = b.k;
--> 18|16
CREATE INDEX ON many (k);
CREATE INDEX ON middle (k);
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a JOIN many b ON a.k = b.k;
--> 8|8|8|19|7122|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a LEFT JOIN many b ON a.k = b.k;
--> 10|10|8|26|7122|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a RIGHT JOIN many b ON a.k = b.k;
--> 2503|8|2503|19|3129271|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM few a FULL JOIN many b ON a.k = b.k;
--> 2505|10|2503|26|3129271|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a JOIN few b ON a.k = b.k;
--> 8|8|8|7122|19|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a LEFT JOIN few b ON a.k = b.k;
--> 2503|2503|8|3129271|19|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a RIGHT JOIN few b ON a.k = b.k;
--> 10|8|10|7122|26|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a FULL JOIN few b ON a.k = b.k;
--> 2505|2503|10|3129271|26|14463
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM middle a JOIN many b ON a.k = b.k;
--> 2650|2650|2650|1448916|3209716|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM middle a LEFT JOIN many b ON a.k = b.k;
--> 2750|2750|2650|1504466|3209716|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM middle a RIGHT JOIN many b ON a.k = b.k;
--> 3422|2650|3422|1448916|4231778|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM middle a FULL JOIN many b ON a.k = b.k;
--> 3522|2750|3422|1504466|4231778|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a JOIN middle b ON a.k = b.k;
--> 2650|2650|2650|3209716|1448916|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a LEFT JOIN middle b ON a.k = b.k;
--> 3422|3422|2650|4231778|1448916|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a RIGHT JOIN middle b ON a.k = b.k;
--> 2750|2650|2750|3209716|1504466|1775740796
SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id), sum(a.id::bigint * b.id) FROM many a FULL JOIN middle b ON a.k = b.k;
--> 3522|3422|2750|4231778|1504466|1775740796
SELECT a.id, b.id FROM middle a LEFT JOIN many b ON a.k = b.k WHERE b.id IS NULL ORDER BY a.id LIMIT 5;
--> 11|NULL
--> 22|NULL
--> 33|NULL
--> 44|NULL
--> 55|NULL
CREATE INDEX ON middle (id);
SELECT a.id, b.id FROM middle a LEFT JOIN many b ON a.k = b.k AND b.id > 0 WHERE a.id > 100 ORDER BY a.id, b.id LIMIT 5;
--> 101|101
--> 101|1101
--> 101|2101
--> 102|1102
--> 102|2102
SELECT a.id, b.w FROM middle a JOIN many b ON a.w < b.w ORDER BY a.id, b.id LIMIT 3;
UPDATE few SET w = m.w FROM many m WHERE m.k = few.k AND m.id BETWEEN 1400 AND 2450;
SELECT * FROM few ORDER BY id;
--> 1|7|many 5
--> 2|7|many 5
--> 3|NULL|c
--> 4|99999|d
--> 5|40|e
DELETE FROM many USING few WHERE many.k = few.k;
SELECT count(*) FROM many;
--> 2495
