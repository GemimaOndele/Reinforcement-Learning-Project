# R2 — Exécution Colab (GPU) : entraînement et évaluation

Le notebook téléchargeable `R2_SceneFocusAI_Training_Evaluation.ipynb` automatise cette procédure. Placez `archive.zip` dans `MyDrive/SceneFocusAI/data/archive.zip`, activez un runtime T4 et exécutez les cellules dans l'ordre.

Le notebook :
1. clone la branche `R2-data-classifier` ;
2. installe les dépendances et extrait le dataset ;
3. régénère l'EDA et le manifeste anti-fuite (seed 42) ;
4. entraîne ResNet18 avec augmentation régionale ;
5. entraîne une ablation `--full-image-only` avec le même manifeste ;
6. sélectionne chaque checkpoint sur le F1 macro de validation ;
7. évalue les deux checkpoints sur le test officiel, sans l'utiliser pour le réglage ;
8. vérifie l'API `SceneClassifier.predict()` et copie les artefacts dans Google Drive.

Les métriques ne sont pas préremplies : elles doivent provenir de l'exécution GPU réelle. Le notebook sauvegarde les checkpoints, historiques, métadonnées, métriques et matrices de confusion.
