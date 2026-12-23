# Candidat technique non fusionné

Sources épinglées : R1 #34 258c7e5391d0bd43315420c4701b11cc2e2486ce, R2 #35 101323d2902b731f6d3a33f213573aea9f4f65da, R3 #36 43043d7c476a4bc43981c6f410f0e63175fdc5ae, application #37 6dd7f3b2e8281a1a67689b54a87c5e4cf14b0aa9.

Ce candidat copie les blobs scientifiques exacts (sans écraser README ni workflows communs) pour exécuter les tests ensemble et préparer Colab. Il ne remplace ni les quatre PR ni leurs approbations. Pas de modèle entraîné inclus. La branche ne doit pas servir de preuve de fusion ni de livraison finale. Les workflows de branche d'origine sont exclus; la CI intégrée teste les modules directement.


## Entraînement réel en une commande

Utiliser Google Colab GPU, ou un poste local avec PyTorch. Depuis la branche candidate, installer requirements.txt. Récupérer le dataset Intel officiel et le manifeste exact R2 auprès d'Aminata. Ne pas régénérer silencieusement le split.

```bash
python scripts/run_scientific_pipeline.py --data-root /content/intel --manifest /content/data_manifest.csv --cnn /content/resnet18_best.pt --output /content/scenefocus-evidence --device cuda --seed 42 --episodes 1000
```

Si le checkpoint R2 n'est pas disponible et si l'équipe décide de réentraîner, remplacer --cnn ... par --train-cnn --epochs 10. Le pipeline audite les doublons exacts entre splits et s'arrête si nécessaire, sélectionne REINFORCE uniquement sur validation puis lance l'évaluation officielle avec les mêmes paramètres de fenêtre (0.75) que l'environnement d'entraînement. Il produit les deux checkpoints, les hashes, le manifeste, les métriques et les versions logicielles. La seed 42 est la première expérience, pas une preuve de généralisation ; des seeds supplémentaires sont à réaliser selon le budget GPU.

Pour tester l'application avec les fichiers produits, depuis la branche candidate :
```bash
export SCENEFOCUS_CNN=/content/scenefocus-evidence/models/resnet18_best.pt
export SCENEFOCUS_POLICY=/content/scenefocus-evidence/models/best_reinforce_checkpoint.pt
export SCENEFOCUS_SELECTION=/content/scenefocus-evidence/results/validation_selection.json
python -m streamlit run app/streamlit_app.py
```

Les résultats du candidat doivent être identifiés par son SHA. Réexécuter la recette sur la version réellement intégrée et approuvée avant la livraison. Le PDF, la vidéo, les captures finales et le reçu final ne sont pas fabriqués par le pipeline.
