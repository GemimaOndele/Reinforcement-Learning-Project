# R2 — Analyse exploratoire du dataset Intel Image Classification

## Source et périmètre
L'archive Intel Image Classification contient les dossiers `seg_train`, `seg_test` et `seg_pred`. Les deux premiers sont étiquetés. `seg_pred` contient des images sans label et n'est pas utilisé pour l'apprentissage supervisé ni pour le calcul des métriques.

## Volumétrie et répartition
- **Train fourni : 14 034 images**
- **Test officiel : 3 000 images**
- **Images non étiquetées seg_pred : 7 301** (exclues de l'apprentissage et du test)

| Classe | Train | Test officiel |
|---|---:|---:|
| buildings | 2 191 | 437 |
| forest | 2 271 | 474 |
| glacier | 2 404 | 553 |
| mountain | 2 512 | 525 |
| sea | 2 274 | 510 |
| street | 2 382 | 501 |
| **Total** | **14 034** | **3 000** |

![Répartition par classe](figures/class_distribution.svg)

La distribution est relativement équilibrée. Dans le train, `mountain` est la classe la plus représentée (2 512) et `buildings` la moins représentée (2 191). Dans le test, `glacier` est la plus représentée (553) et `buildings` la moins représentée (437).

## Dimensions et formats
Les 17 034 images étiquetées ont été vérifiées individuellement :
- largeur : **150 pixels** pour toutes les images ;
- hauteur : **76 à 150 pixels** dans `seg_train` ;
- hauteur : **72 à 150 pixels** dans `seg_test` ;
- mode couleur : **RGB** pour toutes les images ;
- images illisibles : **0**.

![Distribution des hauteurs](figures/image_heights.svg)

La grande majorité des images a une hauteur de 150 pixels ; quelques images sont plus courtes. Le pipeline du classificateur redimensionne les images en 224 × 224 avant l'inférence. L'entraînement principal utilise en plus `RandomResizedCrop` (échelle 0,25–1,0 ; ratio 0,75–1,33) pour apprendre sur des cadrages régionaux.

## Contrôle qualité et décisions
- Toutes les images étiquetées ont été ouvertes et vérifiées ; aucune image corrompue n'a été détectée.
- Toutes les images sont RGB.
- Le test officiel est conservé pour l'évaluation finale et ne sert pas à sélectionner le checkpoint.
- La préparation du manifeste calcule les empreintes SHA-256, déduplique les copies binaires et vérifie l'absence de fuite de contenu entre train, validation et test.
- Les images de `seg_pred` ne sont pas utilisées, car elles ne possèdent pas de labels.

Le rapport structuré complet est disponible dans `outputs/eda_report.json`.


## Nettoyage des doublons ambigus et effectifs du manifeste

L'audit SHA-256 de l'archive fournie a relevé **13 contenus identiques rangés sous des labels différents** : 3 collisions entre train et test officiel, et 10 collisions internes au train. Aucun label n'est choisi automatiquement.

- Pour les 3 collisions train/test, l'image officielle du test est conservée et la copie train est exclue.
- Pour les 10 collisions internes au train, toutes les copies ambiguës sont exclues du pool train/validation.
- Le pipeline s'arrête si le test officiel contient lui-même le même contenu sous plusieurs labels.

Après ce nettoyage, le pool train unique contient **14 006 images**. Avec une séparation stratifiée 80/20 et `random_state=42`, les effectifs attendus sont :

| Split | Images | buildings | forest | glacier | mountain | sea | street |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 11 204 | 1 750 | 1 815 | 1 918 | 2 003 | 1 817 | 1 901 |
| Validation | 2 802 | 437 | 454 | 480 | 501 | 455 | 475 |
| Test officiel | 3 000 | 437 | 474 | 553 | 525 | 510 | 501 |

Ces effectifs sont calculés depuis l'archive fournie avec la politique de nettoyage documentée. Le workflow V2 doit régénérer le CSV et confirmer ces valeurs avant l'entraînement. Le détail des collisions est dans `outputs/duplicate_label_audit.json` et les statistiques dans `outputs/eda_report.json`.


## Galerie d'exemples — validation réelle du 21/12/2026

Une galerie reproductible de 24 exemples (4 par classe) a été générée à partir du split train uniquement. La sélection est déterministe ; le script vérifie les empreintes SHA-256 du manifeste et des images et écrit un fichier JSON de provenance. La recette réelle GitHub Actions [50728747945](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50728747945) a réussi sur le manifeste Intel gelé : 24 images, 6 classes et empreintes vérifiées. L'artefact de provenance est [17407013870](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50728747945/artifacts/17407013870), SHA-256 `c4ad515d15077eb551e0ac567adb3e39c4f3c0161bbbaa8b8f7ddf2af8d2ed88`.

Les fichiers image ne sont pas republiés dans le dépôt tant que la licence de redistribution du dataset n'est pas confirmée ; la galerie peut être régénérée localement avec le script versionné `docs/generate_eda_gallery.py`.
