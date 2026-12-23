# R4 — Résultats de l'évaluation CNN seul / CNN + REINFORCE

> **Référence historique V1, seed 42 (run 48547512163).** Ces résultats ne sont pas ceux de la V2. La V2 (run 50548364859 : CNN réentraîné, 3 seeds de politique, départ plein cadre) est décrite dans [EXPLORATION_V2.md](EXPLORATION_V2.md) et dans le rapport PDF généré par `webapp/release/build_v2_report.py`. Ne pas mélanger les chiffres V1 (CNN 93,03 %) et V2 (CNN 92,77 %).

Candidat évalué : CNN ResNet18 et politique REINFORCE de la préversion `scientific-candidate-seed42-bd3b78c`
(seed 42, politique sélectionnée sur validation). Test officiel Intel : **3 000 images**, jamais utilisé pour un réglage.
Exécution : run [48547512163](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/48547512163),
CPU GitHub Actions (4 vCPU, 2 threads PyTorch, torch 2.15.0+cpu), durée 2 h 24.
Modules R1/R2/R3 épinglés : `integration-candidate@48cb6ee`. Protocole : [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md).
Données brutes : [`r4/r4_summary.json`](r4/r4_summary.json), [`r4/robustness_table.csv`](r4/robustness_table.csv),
[`r4/robustness_table.md`](r4/robustness_table.md). Les prédictions image par image sont dans l'artefact du run.

## 1. Test propre

| Méthode | Accuracy [IC 95 %] | F1 macro | Appels CNN / image | Latence CPU (ms) | Δ vs CNN [IC 95 % bootstrap] | McNemar p |
|---|---:|---:|---:|---:|---|---:|
| CNN image entière | **93,03 %** [92,1 ; 93,9] | 93,15 % | 1 | 32 | — | — |
| Recadrage central 0,75 | 90,97 % [89,9 ; 91,9] | 91,13 % | 1 | 32 | −2,07 [−2,93 ; −1,23] | 1,4e-6 |
| Recadrage aléatoire 0,75 | 90,23 % [89,1 ; 91,2] | 90,42 % | 1 | 32 | −2,80 [−3,67 ; −2,03] | 6,0e-11 |
| **CNN + REINFORCE** | 90,97 % [89,9 ; 91,9] | 91,13 % | 2 | 69 | −2,07 [−2,93 ; −1,23] | 1,4e-6 |
| Grille 19 fenêtres, confiance max (sans label) | 89,97 % [88,8 ; 91,0] | 90,06 % | 19 | 619 | −3,07 [−3,97 ; −2,20] | 3,5e-11 |
| Grille oracle (label, **non déployable**) | 98,03 % [97,5 ; 98,5] | 98,12 % | 19 | 619 | +5,00 [+4,23 ; +5,80] | 1,4e-45 |

![Comparaison](r4/figures/01_comparaison_methodes.png)
![Matrices de confusion](r4/figures/02_matrices_confusion.png)

**Lecture.**
- La politique REINFORCE choisit **STOP à la première action sur 3 000/3 000 images** (`agent_stop`). Elle reproduit
  exactement le recadrage central initial : mêmes prédictions, et 113 images où seul le CNN a raison contre 51 où seul
  REINFORCE a raison. Elle est **significativement moins bonne** que le CNN seul (−2,07 points, IC excluant 0).
- La **borne oracle** montre une marge réelle : sur 150 images (5 %) que le CNN rate, au moins une des 19 fenêtres
  est bien classée. Une sélection de région *peut* donc aider en principe.
- Choisir la fenêtre la plus confiante (−3,07 points) fait **pire** que l'image entière : la confiance du CNN n'est
  pas un bon critère de sélection. Une politique apprise doit faire mieux que cette heuristique pour être utile.

## 2. Convergence de l'entraînement REINFORCE

![Convergence](r4/figures/06_convergence_reinforce.png)
![Actions](r4/figures/05_actions_reinforce.png)

Le taux de STOP passe d'environ 0,3 à 1,0 vers l'épisode 400, et la longueur d'épisode tombe à 1 action. La reward
plafonne à environ 0,085, ce qui correspond à STOP immédiat (−0,01 + bonus 0,10). Tous les checkpoints de validation
(épisodes 200 à 1000) sont identiques, donc la sélection sur validation ne départage rien. Causes et correctifs
proposés : revue de la PR #34.

## 3. Robustesse (test perturbé, mêmes 3 000 images)

| Condition | CNN image entière | CNN + REINFORCE | Δ [IC 95 %] |
|---|---:|---:|---|
| propre | 93,03 % | 90,97 % | −2,07 [−2,93 ; −1,23] |
| flou r=1,5 | 73,00 % | 64,27 % | −8,73 [−9,97 ; −7,57] |
| flou r=3 | 54,40 % | 46,97 % | −7,43 [−8,80 ; −6,20] |
| luminosité ×0,4 | 90,63 % | 87,30 % | −3,33 [−4,33 ; −2,37] |
| luminosité ×1,8 | 88,77 % | 85,73 % | −3,03 [−4,10 ; −1,93] |
| bruit σ=15 | 89,67 % | 83,57 % | −6,10 [−7,23 ; −5,07] |
| bruit σ=35 | 69,60 % | 43,60 % | −26,00 [−27,67 ; −24,43] |
| occultation 15 % | 87,07 % | 81,73 % | −5,33 [−6,47 ; −4,20] |
| occultation 30 % | 74,33 % | 64,40 % | −9,93 [−11,50 ; −8,43] |
| distracteurs bord 10 % | 62,03 % | **90,97 %** | **+28,93** [+27,13 ; +30,77] |
| distracteurs bord 18 % | 36,73 % | **61,73 %** | **+25,00** [+23,33 ; +26,70] |
| JPEG q=20 | 88,57 % | 82,37 % | −6,20 [−7,30 ; −5,17] |
| JPEG q=8 | 72,27 % | 62,80 % | −9,47 [−10,87 ; −8,10] |

Toutes les différences sont significatives (McNemar p < 1e-6).

![Robustesse](r4/figures/03_robustesse.png)
![Delta](r4/figures/04_delta_reinforce_vs_cnn.png)

**Lecture.**
- Pour les perturbations **globales** (flou, bruit, luminosité, JPEG, occultation aléatoire), recadrer fait perdre de
  l'information et aggrave l'écart avec le CNN, jusqu'à −26 points avec un bruit fort, parce que l'agrandissement du
  recadrage amplifie le bruit.
- Pour les **distracteurs en périphérie**, le recadrage gagne +25 à +29 points. Attention : ce gain vient de la fenêtre
  centrale **fixe** (le recadrage central donne exactement les mêmes chiffres), pas d'une stratégie apprise. Avec 10 %
  de bande, la fenêtre 0,75 exclut entièrement les distracteurs (90,97 % = score propre). C'est le scénario qui
  motive la sélection de région, et c'est là qu'un agent qui apprend vraiment à se déplacer devrait faire mieux que le
  recadrage central (cas 18 %).

![Exemples propres](r4/figures/07_exemples_propre.png)
![Exemples distracteurs](r4/figures/08_exemples_perturbation_la_plus_dure.png)

## 4. Conclusions pour le rapport
1. Avec ce candidat, **CNN + REINFORCE ne bat pas le CNN seul** sur le test propre (−2,07 points, significatif). C'est un
   résultat négatif valable : la politique s'est effondrée sur STOP.
2. La sélection de région a un **potentiel démontré** (oracle +5 points ; distracteurs périphériques +25 à +29 points
   avec un simple recadrage), mais il n'est pas exploité par la politique actuelle.
3. Leviers prioritaires, à tester sur validation uniquement : CNN entraîné avec `RandomResizedCrop` (R2) ; fenêtre
   initiale 1,0 ou action « agrandir » et bonus relatif à l'image entière (R3) ; entropie, STOP masqué au pas 0 et
   budget ≥ 5 000 épisodes, seeds 43 et 44 (R1).
4. Coût : REINFORCE double les appels au CNN (2 au lieu de 1) et la latence (69 ms au lieu de 32 ms sur CPU).

Limites : une seule seed d'entraînement ; split reconstruit par le candidat (manifeste R2 officiel non encore
publié) ; pas de test externe (Places365/SUN397) ; perturbations synthétiques seulement.

**À refaire** sur les modèles finaux : relancer le workflow `R4 évaluation`, puis `R4 publier les résultats`
(entrée `run_id`).
