# Exécuter les expériences REINFORCE (contribution R1)

Le runner R1 est volontairement indépendant du code de l'environnement et du CNN.
Il attend deux factories qui construisent des environnements Gymnasium :
une factory d'entraînement et une factory de validation. Cela permet de brancher
le code partagé sans importer les labels dans l'agent.

## Contrat des factories

Créer dans le module de l'environnement une fonction appelable au format
`package.module:create_train_env` et une fonction de validation. Chaque factory
doit retourner un environnement qui respecte `reset(seed=...)` et
`step(action) -> observation, reward, terminated, truncated, info`.
L'observation remise à l'agent doit être RGB uint8 de forme (224, 224, 3), avec
six actions dans l'ordre documenté dans `docs/INTERFACES.md`.

Les arguments spécifiques à la factory sont passés en JSON avec
`--train-env-kwargs` et `--eval-env-kwargs`. Ne pas passer de label à l'agent,
ni à l'observation ni à une règle d'arrêt en validation/test.

## Lancer

```bash
python scripts/train_reinforce.py \
  --train-env-factory package.environment:create_train_env \
  --eval-env-factory package.environment:create_validation_env \
  --episodes 1000 --eval-episodes 100 --batch-size 8 \
  --seed 42 --device cpu --output-dir results/reinforce/run_01
```

Le runner valide périodiquement la politique après les mises à jour (par défaut tous les 10 lots), sur les mêmes seeds de validation pour rendre les checkpoints comparables. Il sauvegarde le checkpoint final et un checkpoint candidat à chaque validation (`reinforce_checkpoint_episode_XXXXXX.pt`). Par défaut, la récompense de validation n'est ni utilisée pour sélectionner un checkpoint ni reportée dans le CSV : la sélection doit se faire avec les métriques de classification calculées hors agent sur le split de validation, labels réservés à ces métriques. Les métriques de validation sans label (longueur moyenne et taux d'action STOP) sont conservées. La validation est déterministe et ne met pas à jour la politique.

L'option `--validation-reward-is-label-free` réactive la sélection automatique par récompense, mais elle ne doit être utilisée que si l'équipe a vérifié que la récompense de l'environnement de validation ne dépend d'aucun label. Ne pas l'activer avec la récompense supervisée utilisée à l'entraînement.

## Générer les courbes

```bash
python scripts/plot_reinforce.py --run-dir results/reinforce/run_01 --window 20
```

Les courbes de récompense d'entraînement et de taux d'action STOP sont générées à partir des CSV d'un run réel. La courbe de récompense de validation est facultative et n'est produite que lorsque `--validation-reward-is-label-free` a été activé. Le runner ne fabrique aucune métrique. Pour comparer le CNN seul et CNN + REINFORCE,
utiliser exactement le même split, le même checkpoint CNN, le même prétraitement
et le même ensemble de validation/test. Les métriques de classification doivent
être calculées par le protocole d'évaluation commun, hors de l'agent.

## À renseigner au moment de l'intégration

- Le chemin exact des factories d'environnement.
- Le nom et le chargement du checkpoint CNN figé, gérés par l'environnement.
- Les chemins des splits Intel train/validation.
- La définition de récompense validée par l'équipe.
- Les budgets d'interaction et les seeds des expériences.


## Lanceur Intel intégré (R1/R2/R3)

Les interfaces existantes de la PR #35 (R2, commit 101323d) et de R3 (commit f2dcf37) sont maintenant raccordées par `scripts/run_reinforce_intel.py`. Après revue et intégration des trois contributions, placer le manifeste et le CNN figé dans les chemins indiqués. Depuis la racine du dépôt intégré :

```bash
python scripts/run_reinforce_intel.py --data-root data/intel --manifest outputs/data_manifest.csv --classifier outputs/resnet18_best.pt --output-dir results/reinforce/seed42 --preflight
python scripts/run_reinforce_intel.py --data-root data/intel --manifest outputs/data_manifest.csv --classifier outputs/resnet18_best.pt --output-dir results/reinforce/seed42 --seed 42 --episodes 1000 --device auto
python scripts/plot_reinforce.py --run-dir results/reinforce/seed42
```

Adapter les chemins au stockage Colab. Le précontrôle vérifie les classes, les splits, la lecture du modèle, l'observation RGB et les six actions, STOP et l'isolation des labels. Le run réel sélectionne le checkpoint par macro-F1 sur un sous-ensemble fixe stratifié de validation (300 images par défaut ; 0 pour la validation complète). Départage par accuracy puis nombre moyen de pas, puis premier candidat. Le candidat choisi est ensuite évalué sur la validation entière. Les labels de validation restent hors environnement et hors politique ; aucune image du test officiel n'est décodée ni utilisée par ce lanceur pour choisir le modèle. La comparaison finale sur test reste du ressort de R4.

Le fichier validation_selection.json contient les métriques par candidat, les indices de validation utilisés, le résultat de validation complète, les SHA-256 du manifeste et des checkpoints CNN/politique, le commit, le matériel et la durée du runner. Le fichier best_reinforce_checkpoint.pt est la politique sélectionnée. Refaire sur seeds 43 et 44 dans des dossiers distincts après validation du premier run et selon le budget GPU. Le budget 1000 épisodes est un point de départ, pas une preuve de convergence.

La CI R1 integration smoke teste les sources réelles R2/R3 épinglées sans les fusionner : elle emploie des images synthétiques et un ResNet18 non entraîné pour vérifier le câblage, pas pour établir une accuracy scientifique. Le test standard R1 seul ignore ce test inter-branches si les modules R2/R3 sont absents. Aucune mesure Intel réelle n'est disponible tant que le checkpoint d'Aminata et l'exécution GPU ne sont pas fournis. Les doublons par contenu doivent être contrôlés en R2 ; le lanceur vérifie les chemins distincts, pas les empreintes des images.



## Balayage RL-06 : taux d'apprentissage, gamma et reward

Le script `scripts/sweep_reinforce.py` automatise le balayage contrôlé des hyperparamètres. Chaque configuration est entraînée sur train, sélectionnée par macro-F1 sur validation, puis répétée sur plusieurs seeds. Les variantes de reward sont `label` (récompense supervisée, train uniquement) et `confidence` (signal sans labels, ablation). Les labels de validation restent uniquement utilisés hors politique pour les métriques.

Exemple de grille courte pour commencer :

```bash
python scripts/sweep_reinforce.py \
  --data-root data/intel \
  --manifest outputs/data_manifest.csv \
  --classifier outputs/resnet18_best.pt \
  --output-root results/reinforce/sweep_01 \
  --learning-rates 0.0001,0.00005 \
  --gammas 0.95,0.99 \
  --reward-modes label,confidence \
  --seeds 42,43,44 --episodes 1000 --device auto
```

Le script conserve un dossier complet par run (checkpoints, `run_config.json`, CSV, rapports et courbes de convergence), puis produit `sweep_summary.csv`, `sweep_summary.json` et `sweep_macro_f1.png` avec moyenne et écart-type par configuration. Une configuration doit être comparée sur les mêmes seeds, le même manifeste, le même checkpoint CNN et le même sous-ensemble de validation. Ne pas utiliser le test officiel pour régler ces hyperparamètres.

La grille par défaut représente 2 taux d'apprentissage × 2 gammas × 2 rewards × 3 seeds, soit 24 entraînements ; réduire la grille ou le nombre d'épisodes pour un premier essai GPU. Les tests de CI valident le code du balayage sur des données synthétiques ; ils ne constituent pas des résultats expérimentaux Intel.
