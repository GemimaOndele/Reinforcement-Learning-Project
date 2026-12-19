# Recette et livraison finale — SceneFocus AI

## Stockage distant
Dans Neon, choisir le projet scenefocus-ai (production / scenefocus). Dans Connect, copier la chaîne de connexion PostgreSQL avec SSL. Dans Render, ouvrir exclusivement le service scenefocus-ai > Environment > Add Environment Variable ; nom DATABASE_URL, valeur la chaîne copiée, puis Save and deploy. Ne pas copier le secret dans GitHub, dans un ticket, dans une capture ou dans un chat. Vérifier Configuration > Stockage, puis tester une analyse et la récupération via clé privée dans une nouvelle session. Ne jamais inclure cette clé dans une preuve publique. Le test CI utilise un PostgreSQL jetable, pas Neon. Les photos et noms de fichiers ne sont pas stockés en base.

## Recette distante
Le workflow SceneFocus HTTPS preview receipt visite les six pages, vérifie la version Render, teste le chargement d'une image synthétique et son flou, puis ouvre la maquette. Télécharger son artefact scenefocus-preview-receipt. Ces captures sont préliminaires ; elles ne prouvent pas l'inférence réelle. Le workflow SceneFocus PostgreSQL checks teste la persistance et l'isolation sur une base CI jetable. Vérifier Render après ajout du secret.

## Conditions d'intégration
Intégrer R1/R2/R3/R4 après revues indépendantes et CI, sans contourner les protections. Les sources scientifiques actuellement utilisées en CI sont des instantanés ; la version finale doit être le code intégré. Utiliser uniquement le CNN réellement entraîné et la politique sélectionnée sur validation. Ne pas substituer des poids aléatoires. Le service Render est actuellement installé avec requirements-preview.txt ; pour le mode complet, fournir les checkpoints et le rapport de sélection, installer les dépendances CPU PyTorch et scientifiques, contrôler mémoire/latence et quotas avant de changer le plan gratuit. Aucun passage à une offre payante sans accord.

## Dossier de preuves explicite
Préparer un dossier local hors Git avec Rapport_SceneFocus_AI.pdf, models/resnet18_best.pt, models/best_reinforce_checkpoint.pt, results/validation_selection.json, results/test_metrics.json, results/data_manifest.csv, results/environment_versions.txt, results/final_comparison.json, results/final_receipt.json, captures/*.png, demo/SceneFocus_AI_Demonstration.mp4. N'y placer ni secrets, ni données personnelles, ni photos non autorisées. Le rapport de sélection doit provenir du run réel. Le rapport final de comparaison doit contenir split=test, cnn_sha256, policy_sha256, les métriques et le protocole. Le reçu final doit contenir scope=trained-model-real-photos, commit (SHA de l'intégration réellement testée), cnn_sha256, policy_sha256 et checks (objets de statuts). Les clés requises figurent dans REQUIRED_CHECKS du script. N'inscrire passed qu'après un test réellement effectué avec preuve. La vérification structurelle du ZIP ne remplace pas une revue humaine des résultats, PDF et vidéo.

Depuis le dépôt intégré :
```bash
python scripts/build_final_submission.py --evidence /chemin/preuves --check-only
python scripts/build_final_submission.py --evidence /chemin/preuves --output SceneFocus_AI_Rendu_Final.zip
```
Le script archive le code suivi par Git, vérifie les empreintes des modèles/manifeste, exige les preuves et refuse d'écraser une archive existante. Il inclut SOURCE_COMMIT.txt et MANIFEST_SHA256.txt et vérifie l'intégrité de l'archive. Les chemins modèles dans le ZIP diffèrent des chemins de développement : configurer SCENEFOCUS_CNN, SCENEFOCUS_POLICY, SCENEFOCUS_SELECTION après extraction. Enregistrer les versions exactes des bibliothèques utilisées. La vidéo doit montrer les vrais résultats et les exports, sans afficher la clé de récupération ou le secret PostgreSQL.

## Scénario vidéo (après entraînements)
1. Présentation du problème et des six classes.
2. Configuration des checkpoints et empreintes.
3. Importation d'images réelles autorisées ; CNN / RL et trajectoire.
4. Perturbations et comparaison sur une image.
5. Historique privé et exports CSV/JSON.
6. Résultats sur test officiel et limites.
