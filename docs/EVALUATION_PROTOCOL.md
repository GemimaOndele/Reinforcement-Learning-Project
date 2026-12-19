# Protocole d'évaluation R4 — CNN seul / CNN + REINFORCE

Responsable : Omar (R4). Tickets : #23, #24, #25, #26, #27, #28.
Périmètre confirmé le 08/12/2026 : sujet 2, REINFORCE seul agent obligatoire ; DQN et SARSA facultatifs.

## 1. Question évaluée
À classificateur identique et figé, la région choisie par REINFORCE donne-t-elle une meilleure
classification (et une meilleure robustesse) que le CNN appliqué à l'image entière ?

## 2. Règles sans fuite
| Étape | Données | Ce qui est autorisé |
|---|---|---|
| Entraînement CNN (R2) | train | apprentissage, augmentation |
| Entraînement REINFORCE (R1) | train | récompense fondée sur le label |
| Choix du checkpoint CNN / REINFORCE, réglages | validation | macro-F1 validation, récompense sans label |
| Mesure finale (R4) | test officiel Intel (3 000 images), verrouillé | aucune décision, aucun réglage |
| Robustesse (R4) | test officiel perturbé à la volée | idem ; perturbations jamais vues à l'entraînement |

- À l'évaluation, l'environnement est construit avec `reward_mode="confidence"` et `labels=None` ;
  le script refuse un environnement qui porte des labels.
- La politique est évaluée en mode déterministe (argmax).
- Les labels ne sont lus qu'après prédiction, pour les métriques.
- La « grille oracle » utilise le label pour choisir la fenêtre : c'est une **borne supérieure non
  déployable**, uniquement pour mesurer la marge de gain possible d'une sélection de région.

## 3. Méthodes comparées (mêmes images, même CNN, même convention de recadrage)
1. **CNN image entière** — référence obligatoire.
2. **Recadrage central** à 0,75 — identique à la fenêtre initiale de l'environnement.
3. **Recadrage aléatoire** à 0,75 — seed fixe par image.
4. **CNN + REINFORCE** — politique sélectionnée sur validation, max 10 actions.
5. **Grille, confiance max** — 19 fenêtres (image entière + 3×3 à 0,75 et 0,5), fenêtre de plus forte
   confiance, sans label : référence de recherche « force brute » déployable.
6. **Grille oracle** — mêmes 19 fenêtres, choisit une fenêtre correcte si elle existe (non déployable).

## 4. Métriques exportées (#26)
Accuracy avec IC 95 % de Wilson ; précision, rappel et F1 macro ; métriques par classe ; matrice de
confusion ; nombre moyen d'actions et d'appels au CNN ; reward moyenne ; raisons d'arrêt ; latence
moyenne par image ; matériel, versions, empreintes SHA-256 du CNN, de la politique et du manifeste.
Convergence : courbes de reward, longueur d'épisode et taux de STOP issues de `train_metrics.csv`
et `eval_metrics.csv`.

## 5. Comparaison statistique appariée
Chaque méthode est comparée au CNN image entière **sur les mêmes images** :
- tableau 2×2 (seul le CNN a raison / seule la méthode a raison) ;
- test exact de McNemar (bilatéral) ;
- IC 95 % bootstrap apparié (2 000 rééchantillonnages, seed 42) de l'écart d'accuracy.
Un gain n'est annoncé que si l'IC exclut 0. Une seule seed d'entraînement : pas de conclusion sur la
variance entre entraînements tant que les seeds 43 et 44 ne sont pas évaluées.

## 6. Robustesse (#24, #28)
Perturbations appliquées à l'image complète **avant** toute sélection de région, déterministes pour
(seed, index d'image) — `src/evaluation/perturbations.py` :

| Perturbation | Niveau 1 | Niveau 2 | Paramètre |
|---|---|---|---|
| Flou gaussien | 1,5 | 3,0 | rayon (px) |
| Luminosité | 0,4 | 1,8 | facteur |
| Bruit gaussien | 15 | 35 | écart-type (0-255) |
| Occultation | 15 % | 30 % | surface, position aléatoire |
| Distracteurs en bordure | 10 % | 18 % | largeur de bande par bord |
| Compression JPEG | q=20 | q=8 | qualité |

Les distracteurs en bordure sont le cas où une sélection de région devrait aider en principe.
Test externe (Places365 / SUN397) : non réalisé à ce stade (droits et alignement manuel à vérifier) ;
s'il est ajouté, il restera réservé au test.

## 7. Reproduire
```bash
python -m scripts.r4_evaluate --data-root "$INTEL_ROOT" --manifest results/data_manifest.csv \
  --classifier models/resnet18_best.pt --policy models/best_reinforce_checkpoint.pt \
  --train-metrics results/reinforce_run/train_metrics.csv --eval-metrics results/reinforce_run/eval_metrics.csv \
  --output-dir results/r4 --split test --grid --seed 42
```
`--max-per-class N` produit un sous-échantillon stratifié pour un test rapide. Le workflow
`.github/workflows/r4-evaluation.yml` exécute la même commande sur GitHub Actions (CPU) avec les
modules R1/R2/R3 épinglés et les modèles de la préversion `scientific-candidate-seed42-bd3b78c`.

Sorties : `r4_summary.json`, `robustness_table.csv/.md`, `records_*.json` (prédictions par image)
et `figures/01…08_*.png`.
