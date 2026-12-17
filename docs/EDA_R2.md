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
