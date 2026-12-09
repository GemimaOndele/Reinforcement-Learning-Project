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

Les courbes de récompense d'entraînement et de validation ainsi que le taux d'action STOP sont générés uniquement à partir des CSV d'un run réel. La courbe de validation suit la récompense moyenne des checkpoints et son écart-type, pas les épisodes d'évaluation individuels. Le runner
ne fabrique aucune métrique. Pour comparer le CNN seul et CNN + REINFORCE,
utiliser exactement le même split, le même checkpoint CNN, le même prétraitement
et le même ensemble de validation/test. Les métriques de classification doivent
être calculées par le protocole d'évaluation commun, hors de l'agent.

## À renseigner au moment de l'intégration

- Le chemin exact des factories d'environnement.
- Le nom et le chargement du checkpoint CNN figé, gérés par l'environnement.
- Les chemins des splits Intel train/validation.
- La définition de récompense validée par l'équipe.
- Les budgets d'interaction et les seeds des expériences.
