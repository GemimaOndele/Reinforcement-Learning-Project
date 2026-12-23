# SceneFocus AI — bilan scientifique et recette candidate

Statut : candidat technique et scientifique vérifié ; pas encore approuvé par le groupe.
Références : entraînement 48353560936 (commit bd3b78c6dbf60772e154f6a08f5af920f9d5c5e3), recette HTTPS 48382145497 (script 438cc3f, service Render a29cd650), recette CI 48382363918 et CI 48382363979 (ef117a2).

## Résultats mesurés

Intel Image Classification version 2 : 11219 train, 2807 validation, 3000 test officiel inchangé. Huit copies exactes retirées du train, dix copies intra-split signalées. La correction traite les doublons octet-identiques uniquement. Split candidat reconstruit seed 42, pas encore comparé au manifeste d'Aminata. ResNet18 10 epochs, meilleur checkpoint epoch 4 (accuracy validation 93,55 %). REINFORCE 1000 épisodes, checkpoint sélectionné épisode 200 sur validation sans utiliser le test.

| Méthode | Accuracy | Macro F1 | Latence CPU moyenne |
|---|---:|---:|---:|
| CNN image entière | 93,03 % | 93,15 % | 13,75 ms |
| Recadrage central | 90,97 % | 91,13 % | 13,46 ms |
| Recadrage aléatoire | 90,23 % | 90,42 % | 13,46 ms |
| CNN + REINFORCE | 90,97 % | 91,13 % | 29,73 ms |

REINFORCE sélectionne STOP immédiatement sur la validation (100 % des épisodes, une action moyenne). Test : une action moyenne et résultats identiques au recadrage central. Perte de 2,07 points d'accuracy face au CNN. Ce résultat négatif est un résultat scientifique valide ; pas d'optimisation a posteriori sur le test. Une seule seed ; ne pas conclure à une généralisation.

SHA-256 vérifiés :
- CNN 9791a7b19d3af9bd3c59a8de924cae43b73d9485d2e8887fb6f1a036192fd6ca
- RL e9251e76955b0d49adb0a8a6b18dc7903a2bb2a6b6fc7ecf90b2b1d87ad0e219
- Manifeste ada7aea40f3f4366128868e57536b7ebf5c8403f68abff6f625b3ab51da819c9

## Recette vérifiée

HTTPS : six photos du test (une par classe), sortie JSON, six probabilités par moteur, ROI et probabilités REINFORCE conformes à l'évaluation hors ligne, hashes, export CSV individuel, flou/bruit/occultation. CI locale : mêmes vérifications + lot de six fichiers et export CSV à six lignes. CI intégrée : 114 tests réussis, 1 avertissement, aucun ignoré.

Site avec modèles : https://scenefocus-ai-trained-candidate.onrender.com
Prototype : https://scenefocus-ai-prototype.onrender.com
Préversion : https://github.com/GemimaOndele/Reinforcement-Learning-Project/releases/tag/scientific-candidate-seed42-bd3b78c

## Limites de clôture

PostgreSQL CI isolé validé, mais DATABASE_URL absent sur Render : l'historique de la recette est en session uniquement. Les exports ne prouvent pas la persistance de production. Les PR #34–37 restent en revue ; aucune fusion forcée. Le PDF collectif, la vidéo de démonstration et le ZIP définitif doivent être validés en intégrant les résultats réels, la persistance si exigée par le périmètre applicatif, et la décision de l'équipe concernant le protocole candidat. Le candidat ne doit pas être présenté comme la livraison définitive.
