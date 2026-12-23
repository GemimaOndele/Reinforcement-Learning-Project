# R2 — Contrat de synchronisation V2 (R1 / R2 / R3 / R4)

## Objectif

Ce document fixe les éléments R2 qui doivent rester identiques pendant l'expérience V2. La baseline V1 et ses résultats ne sont pas remplacés par les nouveaux entraînements tant que la recette V2 n'est pas validée collectivement.

## Contrat du classificateur partagé

Fichier source : `src/models/classifier.py`.

| Élément | Valeur canonique |
|---|---|
| Architecture | ResNet18 |
| Taille d'entrée | 224 × 224 |
| Couleurs | RGB |
| Normalisation | ImageNet mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225) |
| Classes et ordre | buildings, forest, glacier, mountain, sea, street |
| Sortie | dictionnaire ordonné `{class_name: probability}` |
| API publique | `SceneClassifier.predict(image)` et `predict_top1(image)` |

R3 lit les probabilités dans l'ordre `classifier.class_names` et vérifie que les six clés correspondent. L'environnement expose une observation `uint8` RGB de taille 224 × 224 × 3. Le crop de R3 est redimensionné en 224 × 224 avant l'appel à `predict`; R2 applique la même normalisation ImageNet.

## Contrat du manifeste

Fichier source : `src/data/prepare_dataset.py`.

- Colonnes minimales consommées par R1/R3 : `filepath`, `label`, `split`.
- Colonnes supplémentaires émises par R2 : `source`, `sha256`.
- Les chemins sont relatifs à la racine du dataset.
- Les splits sont `train`, `validation`, `test`.
- Les contenus identiques sont dédupliqués avant la séparation ; les empreintes ne doivent pas se recouper entre les splits.
- Audit du dataset Intel version 2 : 13 SHA-256 ont des labels contradictoires. Les 3 collisions train/test conservent le fichier du test officiel et excluent la copie train ; les 10 collisions train-only sont toutes exclues du train/validation. Aucun label n'est deviné. Une collision à labels multiples à l'intérieur du test officiel provoque un arrêt explicite.
- La CI V2 du 11/12/2026 avait échoué sur une collision glacier/mountain (SHA-256 `95cf645d…`). Le correctif de déduplication conservatrice est désormais repris dans `integration-v2-exploration` : il préserve le test officiel, exclut les copies train/test et met en quarantaine les hashes train-only ambigus. La validation complète du pipeline reste requise avant toute promotion.
- Le test officiel est conservé et ne sert pas à sélectionner le CNN ou la politique.
- Le manifeste V2 est généré une seule fois avec `--seed 42 --validation-fraction 0.2`, puis réutilisé sans modification par les trois entraînements de politique.

## Seeds : distinction importante

- **Seed du manifeste : 42**, fixé une seule fois pour créer exactement les mêmes lignes train/validation/test.
- **Seed du CNN : 42**, fixé dans le workflow V2 pour produire un unique checkpoint CNN partagé.
- **Seeds de REINFORCE : 42, 43, 44**, utilisées pour trois entraînements de politique indépendants contre le même CNN et le même manifeste.

Ne pas régénérer le manifeste avec 43 ou 44 pour les politiques : cela changerait les données et invaliderait la comparaison multi-seeds prévue.

## Augmentation CNN et environnement R3

Le CNN V2 est entraîné avec `RandomResizedCrop(224, scale=(0.25, 1.0), ratio=(0.75, 1.33))` et flip horizontal. L'option `--full-image-only` est une ablation et ne doit pas remplacer le checkpoint principal requis par le workflow V2.

R3 commence en V2 avec une fenêtre initiale pleine (`initial_window_ratio=1.0`). Depuis cette observation plein cadre, les cinq actions non terminales doivent être réellement possibles : UP/DOWN/LEFT/RIGHT sélectionnent une première fenêtre de 75 % orientée vers le bord correspondant, tandis que SHRINK sélectionne le crop central. Les translations suivantes restent relatives à la fenêtre courante. Le masque interdit STOP avant la première sélection. Les récompenses label-based restent réservées au train ; validation et test utilisent la confiance sans transmettre les labels à l'environnement. `score_candidate` mesure la diversité des premières actions et des ROI finales ; la recette V2 échoue explicitement si la politique se réduit à une ROI fixe.

## Vérifications historiques sur le candidat V2 — 19/12/2026

Au 19/12/2026, inspection des branches et fichiers GitHub :

- PR #41 utilise `integration-v2-exploration` (head `2dc0c5d`) au-dessus de `integration-candidate` (base `48cb6ee`).
- Les fichiers `src/models/classifier.py`, `src/data/prepare_dataset.py` et `scripts/train_classifier.py` du candidat V2 correspondent aux versions présentes sur `R2-data-classifier`.
- La factory R3 lit bien `filepath/label/split`, vérifie l'ordre des classes du checkpoint et retire les labels de validation/test.
- Le workflow V2 construit un manifeste unique avec seed 42, entraîne un CNN partagé avec seed 42, puis lance REINFORCE sur les seeds 42, 43 et 44.
- À cette date, le candidat V2 était une PR draft ; ce contrôle de compatibilité n'était pas une approbation scientifique ni une validation de fusion.

Le détail des 13 collisions relevées dans l'archive fournie est consigné dans [outputs/duplicate_label_audit.json](../outputs/duplicate_label_audit.json).

## Correctif du contrôle de doublons

Le manifeste ne doit pas échouer pour les collisions de labels connues du dataset public. Le correctif applique une politique conservative : préserver le test officiel, retirer les doublons train/test contradictoires et mettre en quarantaine les contenus ambigus uniquement présents dans le train. Les tests couvrent les trois cas, y compris le cas où le test officiel lui-même est ambigu.

## Recette R2 avant promotion

1. Vérifier le succès du job CNN du workflow V2 et télécharger l'artefact `v2-cnn-frozen`.
2. Vérifier que le CSV est identique pour les trois jobs REINFORCE et que le checkpoint CNN a la même empreinte dans les trois.
3. Vérifier que chaque `validation_selection.json` référence les empreintes exactes du manifeste et du CNN, et que `test_used_for_selection=false`.
4. Vérifier les trois artefacts de politique et le fichier `frozen_selection.json`.
5. Confirmer que R4 évalue les trois politiques avec le même CNN, le même manifeste et la configuration R3 gelée.
6. Ne promouvoir aucun nouveau checkpoint ni score avant revue collective.

## Commandes de contrôle local

```bash
python -m pytest -q tests/test_data_pipeline.py tests/test_classifier.py
python -m compileall -q src scripts tests
python -m src.data.prepare_dataset --data-root /path/to/intel --output outputs/data_manifest.csv --seed 42 --validation-fraction 0.2
```

Le dernier point doit être exécuté une seule fois pour créer le manifeste de l'expérience ; conserver ensuite ce fichier et son SHA-256 avec les artefacts.


## Correctif de l'exploration initiale V2 — 19/12/2026

L'audit des artefacts R4 seeds 42 et 44 a montré exactement la même séquence `shrink -> stop` sur les 3 000 images, avec des ROI finales identiques. Ce comportement correspondait à une limitation géométrique : depuis une fenêtre pleine, les quatre translations étaient rabattues sur les bords et seule l'action SHRINK était valide au premier pas.

Le correctif rend les quatre actions directionnelles valides dès l'observation plein cadre, en initialisant une fenêtre de 75 % vers le haut, le bas, la gauche ou la droite. La validation complète impose désormais au moins trois ROI finales distinctes et au moins 5 % d'actions initiales directionnelles sur tout le split validation. Les anciens résultats V2 restent archivés comme diagnostic et ne doivent pas être présentés comme une politique de localisation validée.
