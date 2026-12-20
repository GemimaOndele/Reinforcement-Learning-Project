# BigQuery — préparation hors ligne (non provisionné)

Le rapport Data Studio en production utilise actuellement un CSV statique. BigQuery n'a pas été provisionné. L'accès navigateur est bloqué (HTTP 403) et le connecteur ChatGPT est désactivé. Google demande un projet de facturation pour sa connexion native Data Studio : https://docs.cloud.google.com/data-studio/connect-to-google-bigquery

## Installation à la demande uniquement
Ne pas utiliser Yadeli, un projet existant sans rapport avec SceneFocus, un projet de facturation non autorisé, ni activer la facturation automatiquement.

1. Créer ou sélectionner un projet **exclusivement SceneFocus**, vérifier son identifiant et ses autorisations. Pour une exploration BigQuery sans facturation, vérifier l'éligibilité au bac à sable : https://docs.cloud.google.com/bigquery/docs/sandbox.
2. Dans ce projet, créer un dataset `scenefocus_r4` (région EU si compatible avec la configuration du projet), puis une table `results_50548364859`.
3. Importer `SceneFocus_R4_scientific.csv` (UTF-8, virgule, une ligne d'en-tête). Utiliser `bigquery_schema.json`, pas d'autodétection. Ne pas ajouter deux fois le même CSV ; en cas de table existante, vérifier ses données avant toute modification.
4. Substituer l'identifiant explicitement validé à PROJECT_ID dans `bigquery_validate.sql` et `bigquery_metrics.sql`. Vérifier les volumes avec une estimation/dry-run et une limite de bytes facturés adaptée avant de lancer de vraies requêtes. Les résultats attendus sont 162 lignes, 162 clés uniques, 13 conditions, 6 méthodes, 3 seeds, 18 lignes clean. La requête de métriques doit produire 54 groupes.
5. Pour la liaison Data Studio, une facturation GCP est requise : obtenir une autorisation financière explicite avant d'associer un compte de facturation. Conserver le rapport CSV existant comme secours. Créer une source BigQuery distincte, vérifier les permissions et confronter les résultats aux CSV avant toute substitution.

Aucune opération réseau ni facturation dans cette préparation. Le SQL d'agrégation a été testé localement sur la copie CSV (SQLite, avec substitution de la table), pas sur BigQuery. Ne pas annoncer une validation BigQuery avant une exécution réelle. Le schéma sépare les identifiants texte, les seeds, effectifs et métriques numériques.
