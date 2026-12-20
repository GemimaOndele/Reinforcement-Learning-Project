# BigQuery — intégration native validée dans Data Studio

La propriétaire a créé le projet dédié `scenefocus-ai`, le dataset `scenefocus_r4` et la table `results_50548364859` via Cloud Shell. Les sorties fournies indiquent `billingEnabled: false`, 162 lignes, 162 clés uniques, 13 conditions, 6 méthodes, 3 seeds et 18 lignes clean. L'expiration de la table est annoncée au 18 février 2027 à 16 h 12 (Paris). Le 20/12/2026, le rapport Data Studio a été vérifié en mode lecteur : source BigQuery native, quatre KPI corrects, 54 groupes méthode-condition avec moyennes accuracy, macro-F1 et latence. Le CSV est conservé comme secours. La facturation et l'expiration sont rapportées d'après les sorties Cloud Shell, non revérifiées de façon indépendante par le connecteur GCP.

## Reproduction ou restauration à la demande uniquement
Ne pas utiliser Yadeli, un projet existant sans rapport avec SceneFocus, un projet de facturation non autorisé, ni activer la facturation automatiquement.

1. Créer ou sélectionner un projet **exclusivement SceneFocus**, vérifier son identifiant et ses autorisations. Pour une exploration BigQuery sans facturation, vérifier l'éligibilité au bac à sable : https://docs.cloud.google.com/bigquery/docs/sandbox.
2. Dans ce projet, créer un dataset `scenefocus_r4` (région EU si compatible avec la configuration du projet), puis une table `results_50548364859`.
3. Importer `SceneFocus_R4_scientific.csv` (UTF-8, virgule, une ligne d'en-tête). Utiliser `bigquery_schema.json`, pas d'autodétection. Ne pas ajouter deux fois le même CSV ; en cas de table existante, vérifier ses données avant toute modification.
4. Substituer l'identifiant explicitement validé à PROJECT_ID dans `bigquery_validate.sql` et `bigquery_metrics.sql`. Vérifier les volumes avec une estimation/dry-run et une limite de bytes facturés adaptée avant de lancer de vraies requêtes. Les résultats attendus sont 162 lignes, 162 clés uniques, 13 conditions, 6 méthodes, 3 seeds, 18 lignes clean. La requête de métriques doit produire 54 groupes.
5. Pour la liaison Data Studio, conserver le rapport CSV existant comme secours. Vérifier les permissions, le volume, la facturation et les résultats avant toute modification. Ne pas activer de facturation ni élargir les accès sans autorisation explicite. Documentation : https://docs.cloud.google.com/data-studio/connect-to-google-bigquery

La connexion actuelle est un instantané scientifique et non une ingestion continue. Le schéma sépare les identifiants texte, les seeds, effectifs et métriques numériques.
