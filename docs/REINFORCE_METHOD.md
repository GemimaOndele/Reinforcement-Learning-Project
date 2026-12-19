# Sujet 2 — Méthode REINFORCE pour SceneFocus AI

> Contribution R1 — état de conception, à valider avec l'implémentation commune.  
> Périmètre confirmé dans RL-02 le 08/12/2026 : REINFORCE est l'algorithme principal ; DQN et SARSA sont des méthodes de comparaison facultatives.

## 1. Objectif et formulation

SceneFocus AI reçoit une image de scène naturelle et apprend à sélectionner, en plusieurs étapes, une région utile à un classificateur CNN commun. Le CNN est pré-entraîné/adapté aux six classes Intel Image Classification puis figé pendant l'apprentissage de l'agent. L'agent ne réapprend donc pas la classification : il apprend une politique de localisation.

On formule la tâche comme un processus de décision de Markov épisodique :

- **État** : observation RGB 224 × 224 de la fenêtre courante, éventuellement concaténée avec des métadonnées non liées à la vérité terrain (coordonnées normalisées, taille relative, étape restante). Si l'équipe retient strictement l'image seule, les métadonnées sont omises et ce choix doit être identique pour les comparaisons.
- **Action** : une action parmi `UP`, `DOWN`, `LEFT`, `RIGHT`, `SHRINK`, `STOP`.
- **Transition** : déplacement/redimensionnement borné de la fenêtre sur l'image originale ; extraction puis redimensionnement de la région.
- **Épisode** : une image, avec un budget maximal d'actions fixé à l'avance.
- **Politique** : distribution catégorielle πθ(a | s), paramétrée par un réseau de neurones.

La fenêtre doit rester dans les limites de l'image. Une action qui sortirait de l'image est soit bornée au bord, soit traitée comme une transition sans déplacement ; la convention choisie doit être documentée et testée. `STOP` termine l'épisode et retourne la meilleure fenêtre rencontrée, selon un critère défini sans utiliser le label pendant l'évaluation.

## 2. Principe de REINFORCE (Monte-Carlo Policy Gradient)

REINFORCE est une méthode *on-policy* de gradient de politique : elle ajuste directement les paramètres θ afin d'augmenter la probabilité des actions qui ont produit des retours élevés.

Pour une trajectoire τ = (s₀, a₀, r₁, ..., sT), le retour actualisé à partir de l'étape t est :

```text
G_t = sum_{k=t}^{T-1} gamma^(k-t) * r_(k+1)
```

L'objectif est de maximiser le retour espéré J(θ) = E_{τ~πθ}[sum_t gamma^t r_(t+1)]. L'estimateur Monte-Carlo du gradient est :

```text
grad J(θ) ~= sum_t (G_t - b(s_t)) * grad_theta log pi_theta(a_t | s_t)
```

où b(s_t) est une baseline indépendante de l'action choisie. Sans baseline, on peut prendre b=0. Avec une baseline, l'estimateur reste non biaisé sous les hypothèses usuelles et sa variance peut diminuer. Une baseline simple est la moyenne mobile des retours ; une baseline apprise peut être ajoutée ultérieurement, mais elle ne doit pas recevoir le label de test.

Mise à jour par descente du négatif de l'objectif (ou montée du gradient) :

```text
theta <- theta + alpha * sum_t A_t * grad_theta log pi_theta(a_t | s_t)
A_t = G_t - b(s_t)
```

En pratique, on minimise la perte de politique `L = -mean(A_t * log_prob(a_t | s_t))`. Les retours/avantages sont détachés du graphe de gradient. Une normalisation des avantages au sein du batch peut stabiliser les mises à jour ; elle doit être activée de façon identique dans les expériences comparées.

## 3. Fonction de récompense proposée

La récompense doit favoriser une région qui conserve l'information de la classe tout en évitant les recadrages arbitrairement minuscules ou les explorations interminables. Proposition de départ, à confronter à l'environnement commun :

- Pendant **l'entraînement uniquement**, le CNN figé fournit p(y | crop), où y est le label de vérité terrain de l'image d'entraînement.
- Gain de qualité entre deux régions : `delta_t = log(p(y | crop_t) + eps) - log(p(y | crop_(t-1)) + eps)`.
- Récompense de transition : `r_t = delta_t - lambda_step - lambda_area * area_penalty_t`, avec `lambda_step >= 0` pour pénaliser les actions inutiles et une pénalité de surface facultative, faible et bornée, si l'équipe souhaite explicitement encourager une fenêtre compacte.
- À `STOP` ou à la limite d'étapes, ajouter éventuellement une récompense terminale liée à la qualité de la meilleure région : `r_T = log(p(y | best_crop) + eps)`. Éviter de compter deux fois le même gain : si cette récompense terminale est utilisée, calibrer les récompenses intermédiaires en conséquence.

La première expérience devrait commencer avec une récompense simple (gain de log-probabilité moins petit coût par action), puis faire une ablation sans pénalité de surface et sans pénalité de pas. La récompense ne doit pas être conçue pour maximiser artificiellement la confiance : rapporter également accuracy et F1 macro sur le jeu de test.

**Règle anti-fuite essentielle :** le label y peut servir à calculer la récompense pendant l'entraînement. Il ne doit jamais être fourni à l'observation, à la politique, à la sélection de l'action, ni au critère d'arrêt en validation/test. En évaluation, on exécute la politique sans label ; le label de test n'est utilisé qu'après coup pour calculer les métriques.

## 4. Exploration, exploitation et arrêt

La politique stochastique échantillonne une action selon πθ(. | s). Cet échantillonnage assure l'exploration ; choisir systématiquement l'action de probabilité maximale pendant l'entraînement supprimerait cette exploration et ne correspondrait plus au comportement on-policy attendu par REINFORCE.

- En entraînement : échantillonner les actions dans la distribution de la politique ; enregistrer log-probabilités, récompenses et états pour chaque trajectoire.
- En validation/test : utiliser une règle déterministe documentée (par exemple argmax) pour rendre les résultats reproductibles, ou plusieurs seeds si l'évaluation reste stochastique.
- Fixer et publier le nombre maximal d'étapes par épisode. L'action `STOP` est apprise ; la limite maximale reste un garde-fou.
- Ne pas arrêter un épisode de validation/test parce que la probabilité de la classe vraie ne progresse plus : cela utiliserait indirectement le label. Un arrêt fondé sur la politique, la confiance prédite ou un budget fixe est autorisé s'il est défini avant le test et identique entre runs.

La politique peut se bloquer dans des séquences répétitives. Les métriques utiles sont le taux de `STOP`, le nombre moyen d'actions, les actions invalides/bornées et la proportion d'épisodes atteignant la limite.

## 5. Entraînement reproductible

1. Charger les splits train/validation/test Intel et le manifeste de données ; préserver le test officiel et fixer les seeds.
2. Entraîner ou charger le CNN commun sur les six classes, vérifier l'ordre des classes, puis figer ses paramètres et son mode d'évaluation.
3. Initialiser la politique ; collecter des épisodes *on-policy* sur le train.
4. Calculer les retours actualisés, la baseline et les avantages ; optimiser la perte REINFORCE.
5. Évaluer périodiquement sur validation sans exposer les labels à l'agent. Sélectionner le checkpoint avec une règle annoncée à l'avance.
6. Évaluer une seule fois les configurations retenues sur le test, avec les labels réservés aux métriques.
7. Répéter avec plusieurs seeds et publier moyenne et dispersion, ainsi que les hyperparamètres et le budget de calcul.

Hyperparamètres à balayer de manière contrôlée : taux d'apprentissage α, facteur d'actualisation γ, taille de batch/trajectoires, nombre d'épisodes, baseline, coût par action, pas de déplacement, facteur de réduction de fenêtre et budget maximal d'étapes. Ne modifier qu'un petit nombre de paramètres à la fois.

## 6. Variance, convergence et limites

REINFORCE utilise des retours Monte-Carlo : les récompenses d'un épisode sont connues après sa terminaison. Cela rend l'algorithme conceptuellement simple, mais les estimations de gradient peuvent avoir une forte variance, surtout lorsque les épisodes sont longs ou les récompenses rares. Une baseline, des trajectoires en batch, des avantages normalisés, un taux d'apprentissage prudent et plusieurs seeds peuvent améliorer la stabilité.

La convergence n'est pas garantie vers un optimum global dans ce problème non convexe. Il faut suivre la moyenne glissante de la récompense, l'accuracy/F1 validation, la longueur des épisodes et la norme du gradient ; surveiller l'effondrement de politique (une action dominante) et le surapprentissage aux scènes d'entraînement. Un gain de confiance n'implique pas nécessairement un gain d'accuracy.

Limites propres à la tâche : le CNN figé peut être incorrect même sur un bon crop ; une région trop petite peut perdre le contexte ; le signal de récompense dépend du CNN ; l'exploration augmente le coût d'inférence ; une politique entraînée sur Intel peut mal généraliser à d'autres domaines.

## 7. Positionnement par rapport à DQN et SARSA

| Méthode | Famille | Mise à jour / politique | Intérêt et limite pour ce projet |
|---|---|---|---|
| **REINFORCE** | Policy gradient, Monte-Carlo, on-policy | Optimise directement πθ via les retours de trajectoire | Naturel pour apprendre une politique stochastique avec action `STOP`; variance élevée et besoin de trajectoires complètes |
| **DQN** | Value-based, off-policy | Approxime Q(s,a), replay buffer et target network ; choisit souvent argmax avec exploration | Réutilise les transitions et peut être efficace ; nécessite de stabiliser l'apprentissage de valeurs et la discrétisation des actions |
| **SARSA** | Value-based, on-policy, TD | Met à jour Q(s,a) à partir de r + γ Q(s',a') avec l'action réellement choisie | Tient compte de la politique exploratoire ; la représentation d'états visuels et l'approximation de Q peuvent être coûteuses/instables |

Pour le périmètre actuel, REINFORCE est l'implémentation prioritaire. DQN et SARSA sont contextualisés dans le rapport mais leur implémentation n'est pas une condition d'acceptation de RL-02.

## 8. Protocole expérimental et critères de réussite

Comparer sur les mêmes splits, le même CNN et des budgets explicités :

1. CNN sur image entière (baseline principale).
2. CNN sur crop central fixe (contrôle spatial).
3. CNN sur crop aléatoire (contrôle de sélection non apprise).
4. CNN sur crop final sélectionné par REINFORCE.

Rapporter au minimum accuracy, précision/rappel/F1 macro, matrice de confusion, récompense moyenne, nombre moyen d'actions, taux de `STOP`, temps d'entraînement et latence d'inférence. Pour la robustesse, évaluer séparément les perturbations annoncées (flou, luminosité, occultation partielle, distracteurs) sans les utiliser pour ajuster les hyperparamètres du test. Montrer des trajectoires/crops représentatifs, y compris des échecs.

Ne revendiquer une amélioration que si elle est observée sur des résultats réels, comparables et reproductibles. Une absence de gain est un résultat à analyser, pas à masquer.

## 9. Références de base

- Williams, R. J. (1992). *Simple statistical gradient-following algorithms for connectionist reinforcement learning*. Machine Learning, 8, 229–256. https://doi.org/10.1007/BF00992696
- Sutton, R. S. & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.), notamment les chapitres sur policy-gradient methods et REINFORCE. http://incompleteideas.net/book/the-book-2nd.html
- Mnih, V. et al. (2016). *Asynchronous Methods for Deep Reinforcement Learning*. ICML. https://arxiv.org/abs/1602.01783 (référence utile pour les méthodes actor-critic et les baselines, pas une implémentation exigée ici).
