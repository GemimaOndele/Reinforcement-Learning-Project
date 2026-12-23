# Environnement Gymnasium — R3

src.environment.RegionSelectionEnv implémente le contrat commun décrit dans docs/INTERFACES.md.

- Observation : crop RGB uint8 redimensionné en 224 × 224 × 3.
- Actions : 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, 4=SHRINK, 5=STOP.
- STOP termine l'épisode (terminated=True). Le budget max_steps interrompt l'épisode (truncated=True). Une patience optionnelle peut aussi terminer l'épisode après plusieurs étapes sans nouveau meilleur score.
- Les coordonnées sont bornées à l'image ; la fenêtre respecte min_window_ratio.
- info contient la fenêtre courante/finale, la meilleure fenêtre, le meilleur score, le compteur de non-amélioration, la raison d'arrêt, les probabilités et la trajectoire, jamais le label.
- load_images_from_class_folders(root) charge les six dossiers dans l'ordre alphabétique convenu. Pour les grands jeux de données, ImagePathDataset et la factory chargent une seule image à la fois afin d'éviter de placer tout Intel en mémoire.

## Sélection de la meilleure région et critères d'arrêt

L'environnement mémorise le meilleur score et la fenêtre qui l'a produit pendant chaque épisode. À STOP ou à la fin du budget, l'observation finale correspond à cette meilleure fenêtre, même si les dernières actions ont dégradé le score. `info["best_window_xyxy"]` et `info["best_score"]` permettent de suivre cette sélection.

Deux variantes du cahier des charges sont disponibles avec `no_improvement_patience=N` (entier strictement positif) :

- `no_improvement_mode="consecutive"` : critère B, le compteur est remis à zéro dès que le score courant dépasse celui de l'étape précédente ; il augmente sinon.
- `no_improvement_mode="since_best"` : critère C, le compteur est remis à zéro uniquement lorsqu'un nouveau meilleur score de l'épisode est obtenu ; une remontée qui reste sous le meilleur score ne le remet pas à zéro.

Dans les deux cas, l'épisode se termine (`terminated=True`, `stop_reason="no_improvement"`) après N étapes sans amélioration selon la référence choisie. Le score utilisé est celui de la vraie classe en mode `label` pendant l'entraînement, et la confiance maximale en mode `confidence` pour validation/test, sans utiliser les labels de ces splits. Par défaut (`no_improvement_patience=None`), seul STOP ou `max_steps` arrête l'épisode.

## Récompense et prévention des fuites

Au reset, l'environnement calcule un score de référence sur l'image entière, puis le score du crop initial. Chaque action reçoit la variation du score du crop depuis l'étape précédente, moins step_cost. À STOP ou à l'arrêt par patience, terminal_bonus n'est accordé que si la meilleure région visitée dépasse le score de référence de l'image entière. Un STOP immédiat sur un crop moins performant ne reçoit donc aucun bonus. La référence est calculée avec le même critère que la récompense de l'épisode.

Pour l'entraînement uniquement, utiliser labels=... et reward_mode="label" : le score est la probabilité de la vraie classe. Pour validation et test, utiliser reward_mode="confidence" sans fournir les labels : le score est la confiance maximale. Les labels de validation/test ne guident ni la récompense ni l'arrêt. La confiance reste un signal opérationnel sans label, pas une métrique d'accuracy ; calculer les métriques finales séparément, hors ligne.

## Exemple

    from src.environment import RegionSelectionEnv, load_images_from_class_folders

    images, labels = load_images_from_class_folders("data/seg_train")
    env = RegionSelectionEnv(images, classifier, labels=labels, reward_mode="label")
    obs, info = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(0)

Le classificateur expose predict(image_rgb). Le classificateur ResNet18 de R2 renvoie un dictionnaire de probabilités ; l'environnement le remet dans l'ordre de class_names du checkpoint. Les classificateurs renvoyant directement un vecteur de six probabilités restent compatibles.

## Intégration avec le pipeline R2

Après génération du manifeste et entraînement du ResNet18 (PR R2), la factory lit le CSV, charge les images et vérifie l'ordre des classes du checkpoint :

    from src.environment import create_env_from_manifest

    train_env = create_env_from_manifest(
        data_root="data",
        manifest_path="outputs/data_manifest.csv",
        checkpoint_path="outputs/resnet18_best.pt",
        split="train",
    )
    validation_env = create_env_from_manifest(
        data_root="data",
        manifest_path="outputs/data_manifest.csv",
        checkpoint_path="outputs/resnet18_best.pt",
        split="validation",
    )

La factory active automatiquement la récompense label-based pour train et la récompense confidence pour validation/test. Les labels de validation/test ne sont pas transmis à l'environnement. Pour utiliser les factories depuis le runner R1, passer `src.environment.factory:create_env_from_manifest` à `--train-env-factory` et `--eval-env-factory`, avec les arguments propres à chaque split dans les options JSON du runner.

## Tests

    python -m pip install -r requirements.txt
    python -m pytest -q


## Exploration et visualisation des trajectoires (issue #21)

Chaque élément de `info["trajectory"]` décrit une étape, l'action, la fenêtre visitée et les scores. La fenêtre finale retenue est indiquée par `selected_window_xyxy`. Pour exporter l'objet `info` d'un épisode, enregistrer son champ `trajectory` en JSON, puis produire la figure :

```bash
python scripts/visualize_trajectory.py \
  --image /chemin/vers/image_originale.jpg \
  --trajectory outputs/trajectory.json \
  --output outputs/trajectory.png
```

Le JSON peut être directement une liste d'étapes ou un objet contenant la clé `trajectory`. La figure superpose les fenêtres numérotées sur l'image originale et trace l'évolution du score et du meilleur score. Les coordonnées hors image et les trajectoires vides sont rejetées. Cette figure est une preuve d'exploration sur un épisode ; elle ne remplace pas les métriques calculées sur plusieurs épisodes et plusieurs seeds.

Dépendance de visualisation : `matplotlib` (déjà listée dans `requirements.txt`).


## Scripts d'expérience REINFORCE — issues #21 et #22

Après entraînement et sélection d'une politique avec le runner R1, exporter un épisode déterministe sur validation (ou test final) et produire sa figure :

```bash
python scripts/record_reinforce_trajectory.py \
  --data-root /chemin/vers/intel-image-classification \
  --manifest outputs/data_manifest.csv \
  --classifier outputs/resnet18_best.pt \
  --policy outputs/reinforce_run/best_reinforce_checkpoint.pt \
  --split validation --image-index 0 --seed 42 \
  --output outputs/evidence/trajectory_seed42.json \
  --plot outputs/evidence/trajectory_seed42.png
```

Le script ne transmet aucun label de validation/test à l'environnement ni à la politique. L'image et les probabilités sont conservées dans le JSON d'évidence ; les labels du manifeste restent hors de l'épisode.

Pour mesurer la variabilité entre plusieurs initialisations (trois seeds par défaut) :

```bash
python scripts/run_reinforce_seeds.py \
  --data-root /chemin/vers/intel-image-classification \
  --manifest outputs/data_manifest.csv \
  --classifier outputs/resnet18_best.pt \
  --output-root outputs/reinforce_multiseed \
  --seeds 42,43,44 --episodes 1000 --device auto
```

Chaque seed produit son propre dossier avec le rapport `validation_selection.json`. Le script agrège accuracy, F1 macro, nombre moyen d'actions (`mean_steps`), nombre moyen d'inférences du classificateur (`mean_classifier_calls`) et taux d'épisodes arrêtés avant le budget, avec moyenne et écart-type dans `seed_summary.json`. Deux inférences sont comptées au `reset()` (image entière de référence et crop initial), puis une par action ; le coût classificateur vaut donc `mean_steps + 2`. Il vérifie que toutes les runs utilisent les mêmes empreintes de manifeste et de checkpoint. La sélection se fait sur validation ; le test officiel ne doit être évalué qu'après gel de la configuration.

Ces commandes exigent les données Intel préparées, le checkpoint ResNet18 R2 et un checkpoint REINFORCE entraîné. Aucune métrique réelle n'est fournie par le code seul : les rapports doivent être produits sur les fichiers locaux de l'équipe.


### Métriques d'un épisode

`summarize_trajectory(info["trajectory"], stop_reason=info["stop_reason"])` retourne le nombre d'actions, les inférences classificateur (deux au reset : référence plein cadre et crop initial, puis une par action), la fréquence de chaque action et les scores. `summarize_episode_metrics([...])` agrège ensuite le nombre moyen d'actions/inférences, leur écart-type et les raisons d'arrêt. Ces fonctions sont indépendantes de l'agent et peuvent être appelées par le runner REINFORCE après chaque épisode.


**Prérequis d'intégration :** cette commande est un outil d'évaluation de bout en bout, pas un modèle factice. Elle nécessite les fichiers R2 `src/models/classifier.py` et le checkpoint ResNet18, ainsi que l'agent et le checkpoint REINFORCE R1. Les PR R1 (#34) et R2 (#35) doivent donc être intégrées à la branche de travail (ou leurs fichiers présents dans un checkout d'intégration) avant l'exécution. La branche R3 conserve uniquement l'adaptateur et les scripts relevant de son périmètre ; elle ne copie pas le code des autres responsables.

## Comparaison expérimentale des régions (CNN seul / contrôles / REINFORCE)

Le script `scripts/evaluate_region_selection.py` compare, sur exactement les mêmes images et avec le même checkpoint ResNet18 :

- `full_image` : CNN sur l'image complète ;
- `center_crop` : CNN sur une fenêtre centrale de même ratio que celle de l'environnement ;
- `random_crop` : CNN sur une fenêtre aléatoire reproductible de même taille ;
- `reinforce` : politique REINFORCE, avec la meilleure fenêtre rencontrée pendant l'épisode.

Il calcule accuracy, précision macro, rappel macro, F1 macro, matrice de confusion, temps moyen, nombre moyen d'appels CNN et nombre moyen d'actions. La récompense cumulée est rapportée pour REINFORCE uniquement. Pour chaque épisode, le JSON conserve la trajectoire, la fenêtre finale, les probabilités et la raison d'arrêt. Le script recalcule également les probabilités de la fenêtre sélectionnée et vérifie qu'elles correspondent à celles mémorisées par l'environnement ; cet appel supplémentaire est signalé séparément comme audit et n'est pas compté dans le coût d'inférence de la politique.

Après avoir produit les checkpoints REINFORCE avec `scripts/run_reinforce_seeds.py`, lancer l'évaluation multi-seeds sur validation avec les politiques propres à chaque seed :

```bash
python scripts/evaluate_region_selection.py \
  --data-root /chemin/vers/intel-image-classification \
  --manifest outputs/data_manifest.csv \
  --classifier outputs/resnet18_best.pt \
  --policy-dir outputs/reinforce_multiseed \
  --split validation --seeds 42,43,44 \
  --max-steps 10 --window-ratio 0.8 \
  --output-dir outputs/roi_evaluation_validation
```

Le dossier `--policy-dir` doit contenir `seed_42/best_reinforce_checkpoint.pt`, `seed_43/...`, etc. Il peut être remplacé par `--policy chemin/vers/un_checkpoint.pt` si une seule politique doit être évaluée avec plusieurs seeds de contrôle. Ajouter `--stochastic-policy` pour évaluer la politique en échantillonnant ses actions ; le mode par défaut est déterministe.

Une fois la configuration figée sur validation, évaluer le test officiel sans réglage supplémentaire :

```bash
python scripts/evaluate_region_selection.py \
  --data-root /chemin/vers/intel-image-classification \
  --manifest outputs/data_manifest.csv \
  --classifier outputs/resnet18_best.pt \
  --policy-dir outputs/reinforce_multiseed \
  --split test --seeds 42,43,44 \
  --max-steps 10 --window-ratio 0.8 \
  --output-dir outputs/roi_evaluation_test
```

Chaque seed produit `evaluation_seed_<N>.json`; l'agrégat `seed_summary.json` contient moyenne et écart-type. Les empreintes SHA-256 du manifeste, du classificateur et de chaque politique identifient les artefacts exacts. Le split test ne doit jamais servir à choisir le checkpoint, les hyperparamètres ou la stratégie d'arrêt. Les temps dépendent du matériel et doivent être rapportés avec son identification. Les images et checkpoints restent locaux et ne doivent pas être commités.


## Ablation de la fenêtre initiale (point de revue R4)

Le réglage historique `initial_window_ratio=0.75` démarre sur un recadrage central : l'agent ne peut ensuite que déplacer ou réduire cette fenêtre, jamais retrouver l'image complète. Il faut donc le comparer à une initialisation plein cadre avant de conclure que la politique améliore (ou dégrade) le CNN seul.

Pour une expérience contrôlée, construire deux environnements identiques à l'exception de ce paramètre :

```python
env_center = create_env_from_manifest(
    data_root="data",
    manifest_path="outputs/data_manifest.csv",
    checkpoint_path="outputs/resnet18_best.pt",
    split="train",
    initial_window_ratio=0.75,
)
env_full = create_env_from_manifest(
    data_root="data",
    manifest_path="outputs/data_manifest.csv",
    checkpoint_path="outputs/resnet18_best.pt",
    split="train",
    initial_window_ratio=1.0,
)
```

Avec `initial_window_ratio=1.0`, la première observation correspond à l'image entière redimensionnée. L'action SHRINK permet ensuite d'explorer des sous-régions tout en conservant les six actions prévues. Ce réglage est une ablation expérimentale, pas un changement silencieux du défaut : consigner le ratio dans chaque configuration/checkpoint et comparer les variantes sur validation avant de verrouiller le test.

## Fenêtre initiale configurable depuis le runner

La factory `create_env_from_manifest(..., initial_window_ratio=...)` transmet explicitement le ratio à `RegionSelectionEnv`. Le runner intégré R1 expose le même paramètre avec `--initial-window-ratio` et l'enregistre dans `validation_selection.json`. Les valeurs de référence à comparer sont 0.75 (recadrage central) et 1.0 (image entière). Train et validation doivent recevoir exactement la même valeur pendant une expérience contrôlée.

**Limite de l’observation :** l’agent reçoit une région RGB recadrée, sans les coordonnées explicites de la fenêtre dans l’image originale.
