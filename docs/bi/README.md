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

Le rapport a été créé avec le connecteur natif d'import CSV, testé en lecture (162 lignes ; filtre clean = 18 lignes) le 20 décembre 2026. Pour consulter, utiliser le compte Google propriétaire ou obtenir un accès auprès de celui-ci. Les autorisations de partage n'ont pas été élargies. Filtrer par méthode, condition et/ou seed ; utiliser une moyenne, jamais une somme, pour les métriques si des regroupements sont ajoutés.

Cette annexe est un instantané des résultats, pas un flux temps réel. Le centre de supervision React/FastAPI demeure indépendant. Aucune ressource GCP ou BigQuery n'a été créée ni facturée ; aucun projet cloud tiers n'a été modifié. Pour un futur rafraîchissement, importer un nouveau CSV provenant d'une exécution scientifiquement validée en évitant les doublons. Le rapport BI est intégré à l'annexe E du script de génération PDF ; le workflow de livraison vérifie la reproductibilité du CSV si le run 50548364859 est sélectionné. Voir [préparation BigQuery](BIGQUERY.md) pour le schéma et les requêtes. BigQuery n'est pas connecté.
