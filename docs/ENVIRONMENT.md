# Environnement Gymnasium — R3

src.environment.RegionSelectionEnv implémente le contrat commun décrit dans docs/INTERFACES.md.

- Observation : crop RGB uint8 redimensionné en 224 × 224 × 3.
- Actions : 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, 4=SHRINK, 5=STOP.
- STOP termine l'épisode (terminated=True). Le budget max_steps interrompt l'épisode (truncated=True).
- Les coordonnées sont bornées à l'image ; la fenêtre respecte min_window_ratio.
- info contient la fenêtre, les probabilités du classificateur et la trajectoire, jamais le label.
- load_images_from_class_folders(root) charge les six dossiers dans l'ordre alphabétique convenu.

## Récompense et prévention des fuites

Pour l'entraînement uniquement, utiliser labels=... et reward_mode="label". La récompense d'une transition est l'évolution de la probabilité de la vraie classe, moins step_cost, avec terminal_bonus si la classe prédite est correcte à STOP. Le label reste privé à l'environnement et n'est jamais fourni à la politique.

Pour validation et test, utiliser reward_mode="confidence" sans fournir les labels. La récompense utilise l'évolution de la confiance maximale du classificateur, moins le coût d'étape ; STOP ajoute un bonus proportionnel à cette confiance. Cette récompense est un signal opérationnel sans label, pas une métrique d'accuracy. Calculer les métriques finales séparément, hors ligne.

## Exemple

    from src.environment import RegionSelectionEnv, load_images_from_class_folders

    images, labels = load_images_from_class_folders("data/seg_train")
    env = RegionSelectionEnv(images, classifier, labels=labels, reward_mode="label")
    obs, info = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(0)

Le classificateur expose predict(image_rgb) et renvoie six probabilités, pour une image RGB uint8.

## Tests

    python -m pip install -r requirements.txt
    python -m pytest -q
