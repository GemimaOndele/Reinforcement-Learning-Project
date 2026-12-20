-- Run after importing the CSV. Expected 162 rows, 162 keys, 13 conditions, 6 methods, 3 seeds, 18 clean rows.
SELECT COUNT(*) AS rows_total,
       COUNT(DISTINCT CONCAT(method, '|', condition, '|', CAST(policy_seed AS STRING))) AS unique_keys,
       COUNT(DISTINCT condition) AS conditions,
       COUNT(DISTINCT method) AS methods,
       COUNT(DISTINCT policy_seed) AS seeds,
       SUM(CASE WHEN condition = 'clean' THEN 1 ELSE 0 END) AS clean_rows
FROM `PROJECT_ID.scenefocus_r4.results_50548364859`
WHERE scientific_run_id = '50548364859' AND split = 'test';
