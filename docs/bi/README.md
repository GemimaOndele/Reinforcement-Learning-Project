# SceneFocus AI — Data Studio (annexe BI)

Rapport Google Data Studio : https://datastudio.google.com/reporting/d5f10850-0603-462a-89d8-0ea1784f7949/page/EmqFG

Source : [exécution scientifique corrigée 50548364859](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50548364859).
Le CSV contient 162 lignes uniques (méthode, condition, seed), 13 conditions et 6 méthodes au total, 3 seeds (42,43,44). Les deux grilles ne sont évaluées que sur clean. Chaque ligne représente 3 000 images du même test : ne pas sommer les effectifs comme des images indépendantes. L'oracle est un plafond théorique, non une méthode déployable. Les scores sont des fractions [0,1] ; la latence est exprimée en ms, mesurée sur les runners scientifiques, et ne représente pas la latence de Render.

## Reproduction
```bash
gh run download 50548364859 -R GemimaOndele/Reinforcement-Learning-Project -p 'v2-r4-test-seed-*' -D artifacts
python docs/bi/export_r4_bi.py artifacts /tmp/SceneFocus_R4_scientific.csv --run-id 50548364859
sha256sum /tmp/SceneFocus_R4_scientific.csv
```

SHA-256 vérifié : `0fa028764513bb4f72ae3de91a85fe5c76fada1a4b4b35b7d6b9de2e004afe69`.

Le 20 décembre 2026, le rapport a été raccordé à la table BigQuery native `scenefocus-ai.scenefocus_r4.results_50548364859`. La source CSV initiale est conservée comme secours. Les deux pages sont accessibles au compte propriétaire (aucun élargissement du partage) : [résultats détaillés](https://datastudio.google.com/reporting/d5f10850-0603-462a-89d8-0ea1784f7949/page/EmqFG) et [dashboard scientifique](https://datastudio.google.com/reporting/d5f10850-0603-462a-89d8-0ea1784f7949/page/p_f9qxxljeae). Le mode lecteur a affiché les 4 KPI (162 lignes, 13 conditions, 6 méthodes, 3 seeds) et le tableau de 54 groupes méthode × condition avec AVG accuracy, AVG macro_f1 et AVG mean_latency_ms. Ces groupes sont uniquement ceux effectivement évalués ; ne pas assimiler leur couverture à un plan factoriel complet.

Il s'agit d'un instantané du run R4, pas d'un flux temps réel. Le centre React/FastAPI demeure indépendant. Selon les sorties Cloud Shell fournies par la propriétaire, le projet dédié `scenefocus-ai` a la facturation désactivée et la table expire le 18 février 2027 ; conserver le CSV versionné et les scripts de reproduction. Aucun projet Yadeli n'est utilisé. Voir [BigQuery](BIGQUERY.md).
