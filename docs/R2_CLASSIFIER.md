# R2 — Dataset et classificateur CNN

Cette contribution fournit le pipeline du classificateur de référence partagé avec les agents RL. Aucun résultat n'est inventé : les métriques sont produites après une exécution réelle.

## Préparer les données

Télécharger Intel Image Classification depuis Kaggle et décompresser localement pour obtenir `seg_train/` et `seg_test/`, chacun avec les six dossiers de classes. Ne pas commiter les images.

```bash
python -m pip install -r requirements.txt
python -m src.data.prepare_dataset --data-root /chemin/vers/intel-image-classification --seed 42
```

Le manifeste `outputs/data_manifest.csv` référence les images sans les copier. `seg_train` est séparé de manière stratifiée (80 % train, 20 % validation). `seg_test` reste intact et sert uniquement à l'évaluation finale.

## Entraîner ResNet18

```bash
python scripts/train_classifier.py --data-root /chemin/vers/intel-image-classification --manifest outputs/data_manifest.csv --epochs 10 --batch-size 32
```

ResNet18 pré-entraîné ImageNet est adapté à six classes. Le meilleur checkpoint est sélectionné selon l'accuracy de validation. Les poids pré-entraînés peuvent nécessiter un téléchargement initial ; `--no-pretrained` permet de démarrer sans ces poids.

## Évaluer le test officiel

```bash
python scripts/evaluate_classifier.py --data-root /chemin/vers/intel-image-classification --manifest outputs/data_manifest.csv --checkpoint outputs/resnet18_best.pt
```

Le rapport `outputs/test_metrics.json` contient accuracy, F1 macro, rapport par classe et matrice de confusion. Ne pas utiliser le test pour choisir les hyperparamètres.

## API commune aux agents

```python
from PIL import Image
from src.models.classifier import SceneClassifier

classifier = SceneClassifier("outputs/resnet18_best.pt")
probabilities = classifier.predict(Image.open("photo.jpg").convert("RGB"))
label, score = classifier.predict_top1(Image.open("photo.jpg"))
```

Entrée : image PIL ou tableau NumPy RGB. Sortie : dictionnaire de probabilités sur les classes. Prétraitement : RGB, 224 × 224, normalisation ImageNet (mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]). L'API ne reçoit jamais le label réel : celui-ci ne doit pas guider la politique lors de l'évaluation.

## Vérifications

```bash
python -m pytest -q
python -m compileall -q src scripts tests
```

Les tests vérifient la reproductibilité, l'absence de chevauchement et la conservation du test officiel. Les performances réelles restent à mesurer après téléchargement des données et entraînement.
