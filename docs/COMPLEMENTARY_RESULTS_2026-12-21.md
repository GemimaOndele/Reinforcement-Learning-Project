# Recette scientifique complémentaire — 21 décembre 2026

Le modèle V2 déployé reste gelé au commit `63e2c40bbeaa1d8096b98c0cf6dc6c8af18466c5`, run scientifique 50548364859. Les expériences ci-dessous complètent la recette et ne remplacent ni les 3 politiques de 5 000 épisodes ni les résultats R4.

## R1 / R3 — balayage exploratoire

[Run 50728203445](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50728203445) : 18/18 expériences et agrégation réussies, 1 000 épisodes par run, seeds 42/43/44, validation exclusivement, CNN et manifeste gelés. [Résumé JSON/CSV](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50728203445/artifacts/17408676525).

| Configuration | Macro-F1 moyen (%) | Écart-type (points de %) | Accuracy moyenne (%) | Pas moyens |
|---|---:|---:|---:|---:|
| V2 baseline | 93,2567 | 0,0342 | 93,1359 | 2,000 |
| V2 LR 5e-5 | 93,3437 | 0,1321 | 93,2310 | 2,007 |
| V2 gamma 0,95 | 93,2739 | 0,0586 | 93,1596 | 2,000 |
| V2 reward confidence | 93,1527 | 0,3448 | 93,0526 | 2,000 |
| Historique fenêtre 75 % | 92,8632 | 0,0000 | 92,7552 | 1,000 |
| Historique fenêtre 100 % | 93,2618 | 0,0000 | 93,1478 | 1,000 |

Écart-type de population sur trois seeds (historique de ce balayage ; les synthèses R4 V2 utilisent l'écart-type d'échantillon, n = 3), pas un intervalle de confiance. Toutes les configurations V2 font exactement 2 pas en moyenne : comme pour les trois politiques du run 50548364859 (première action DOWN sur 100 % des images, puis STOP), ce balayage ne montre pas de politique dépendante de l'image, et les écarts de macro-F1 de quelques centièmes de point ne sont pas interprétables comme des gains. Fenêtres comparées dans le protocole historique, car V2 impose un départ plein cadre. Le faible gain LR (0,087 point par rapport à baseline) ne suffit pas à démontrer une supériorité statistique ; aucun remplacement du modèle ni choix sur le test. Les deux configurations historiques s'arrêtent en un pas moyen ; la comparaison n'établit pas à elle seule une exploration utile.

## R2 — reproduction indépendante CPU

[Run 50728266384](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50728266384) : source R2 3c6b176, Intel v2, seed 42, 10 epochs, batch 32, LR 1e-4. Même manifeste (SHA-256 `72cd0288241e31a24ddd180cfc7c607b1af500a6b9e9a71ee0ec21f3f6bd8691`), sélection validation, évaluation officielle 3 000 images.

| Configuration | F1 validation (%) | Accuracy test (%) | Macro-F1 test (%) |
|---|---:|---:|---:|
| Region-aware | 93,2618 | 92,7667 | 92,8792 |
| Full-image-only | 93,8069 | 92,9000 | 92,9948 |

Le résultat CPU mono-seed diffère de la recette T4 du 20/12 (macro-F1 test respectivement 92,9014 et 92,8187 % ; checkpoints T4 non récupérés). L'ablation compare des pipelines d'augmentation, pas un crop isolé. Aucun résultat ne démontre une supériorité statistique. Les nouveaux checkpoints CPU et métriques sont [sauvegardés](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50728266384/artifacts/17413922055) (90 jours, ZIP vérifié et empreintes internes). Ne pas les présenter comme des checkpoints GPU récupérés.

## EDA

[Run 50728747945](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50728747945) : galerie de 24 images, six classes, sélection train seule et SHA-256 vérifiés ; [provenance](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50728747945/artifacts/17407013870). Les photos Intel ne sont pas redistribuées ; génération locale par `docs/generate_eda_gallery.py`.

## Livraison et gouvernance

L'archive de référence [50680072652](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50680072652/artifacts/17388390588) et Render V2 correspondent au commit applicatif validé. Le complément documentaire ne change pas le modèle en production. Approbations distinctes des PR #35, #36, #41 et remise Boostcamp par Gémima restent nécessaires.