-- Standard SQL. Replace PROJECT_ID only with an explicitly authorized SceneFocus project.
-- One row per method, condition, seed, scientific run.
SELECT scientific_run_id, condition, method,
       COUNT(DISTINCT policy_seed) AS seeds,
       ROUND(100 * AVG(accuracy), 3) AS accuracy_pct,
       ROUND(100 * AVG(macro_f1), 3) AS macro_f1_pct,
       ROUND(AVG(mean_latency_ms), 3) AS latency_ms,
       ROUND(AVG(mean_classifier_calls), 3) AS classifier_calls,
       ROUND(100 * AVG(delta_accuracy_vs_cnn), 3) AS delta_accuracy_pp
FROM `PROJECT_ID.scenefocus_r4.results_50548364859`
WHERE scientific_run_id = '50548364859' AND split = 'test'
GROUP BY scientific_run_id, condition, method
ORDER BY condition, method;
