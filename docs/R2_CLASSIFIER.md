# R2 — Dataset et classificateur CNN

Ce pipeline prépare Intel Image Classification et fournit un classificateur commun aux agents RL. Aucun résultat n'est inventé : les métriques sont produites après une exécution réelle.

## Données

Télécharger Intel Image Classification depuis Kaggle et décompresser l'archive. Le script accepte les deux structures courantes : `seg_train/<classe>/...` et `seg_train/seg_train/<classe>/...` (même chose pour `seg_test`). Le dossier `seg_pred` est non étiqueté et n'est pas utilisé pour l'entraînement ou le test.

```bash
python -m pip install -r requirements.txt
python -m src.data.eda --data-root /chemin/vers/intel-image-classification
python -m src.data.prepare_dataset --data-root /chemin/vers/intel-image-classification --seed 42 --output outputs/data_manifest.csv --audit-output outputs/duplicate_label_audit.json
```

Le manifeste `outputs/data_manifest.csv` référence les images sans les copier et inclut le SHA-256 de chaque fichier. Le rapport `outputs/duplicate_label_audit.json` est régénéré par la même exécution à partir des fichiers réellement scannés ; il consigne les groupes de doublons, les chemins, labels, splits et règles appliquées. Les copies binaires identiques sont dédupliquées dans `seg_train`; toute copie présente dans `seg_test` est exclue du train/validation, tandis que les fichiers du test officiel sont conservés. La politique de résolution dépend du split : les copies train d'un contenu présent dans le test officiel sont exclues, sans modifier les lignes du test ; les contenus identiques avec labels contradictoires uniquement dans le train sont tous mis en quarantaine. Si le test officiel contient lui-même un même contenu sous plusieurs labels, la préparation échoue avec un diagnostic listant les chemins, labels et splits concernés, car le test ne peut plus être interprété sans ambiguïté. Aucun label n'est deviné et aucun fichier source n'est modifié ou supprimé. L'audit JSON consigne les groupes de doublons et la règle appliquée pour chacun. Le reste de `seg_train` est séparé de manière stratifiée (80 % train, 20 % validation).

## Entraînement et évaluation

```bash
python scripts/train_classifier.py --data-root /chemin/vers/intel-image-classification --manifest outputs/data_manifest.csv --epochs 10 --batch-size 32
python scripts/evaluate_classifier.py --data-root /chemin/vers/intel-image-classification --manifest outputs/data_manifest.csv --checkpoint outputs/resnet18_best.pt
```

ResNet18 pré-entraîné ImageNet est adapté à six classes. Par défaut, l'entraînement applique `RandomResizedCrop(224, scale=(0.25, 1.0), ratio=(0.75, 1.33))` et un flip horizontal afin d'exposer le CNN aux échelles de régions utilisées par R3. Le meilleur checkpoint est sélectionné sur le F1 macro validation, puis départagé par l'accuracy, en cohérence avec R1. Le flag `--full-image-only` désactive cette augmentation pour produire une ablation contrôlée. Les poids pré-entraînés peuvent nécessiter un téléchargement initial ; `--no-pretrained` permet de démarrer sans ces poids. L'évaluation produit accuracy, F1 macro, rapport par classe et matrice de confusion sur le test officiel uniquement. Le checkpoint embarque l'empreinte SHA-256 du manifeste utilisé à l'entraînement ; l'évaluation refuse un manifeste différent. Les sorties `checkpoint_metadata.json` et `test_metrics.json` consignent les empreintes SHA-256 du checkpoint et du manifeste pour rattacher chaque score à ses artefacts exacts.

## API partagée avec R1/R3/R4

```python
from PIL import Image
from src.models.classifier import SceneClassifier
classifier = SceneClassifier("outputs/resnet18_best.pt")
probabilities = classifier.predict(Image.open("photo.jpg").convert("RGB"))
label, score = classifier.predict_top1(Image.open("photo.jpg"))
```

Entrée : image PIL ou tableau NumPy RGB `uint8`/numérique fini dans [0, 255], forme H×W×3. Sortie : dictionnaire ordonné de probabilités sur les six classes (ordre fixe buildings, forest, glacier, mountain, sea, street). Le chargement du checkpoint vérifie le mapping, l'architecture ResNet18, la taille 224 et la normalisation. Prétraitement : RGB, 224 × 224, normalisation ImageNet (mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]). L'API ne reçoit jamais le label réel : celui-ci ne doit pas guider la politique lors de l'évaluation.

## Tests

```bash
python -m pytest -q tests/test_data_pipeline.py tests/test_classifier.py
python -m compileall -q src scripts tests
```


## Analyse exploratoire (EDA)

Le rapport vérifié et les graphiques sont disponibles ici :
- [Rapport EDA détaillé](EDA_R2.md)
- [Métadonnées EDA JSON](../outputs/eda_report.json)
- [Répartition des classes](figures/class_distribution.svg)
- [Distribution des hauteurs](figures/image_heights.svg)

Le notebook et les consignes d'exécution GPU sont décrits dans [le guide Colab R2](../notebooks/R2_COLAB_GUIDE.md). Les métriques finales ne sont pas incluses avant l'entraînement réel.
