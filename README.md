# SceneFocus AI — Reinforcement Learning Project

ECE Paris | MSc2 Intelligence Artificielle | Sujet 2 : REINFORCE | Rendu : 24/12/2026

Assistant de tri et de contrôle des photographies de missions d'inspection et d'observation de terrain. Le projet étudie si REINFORCE améliore la précision et la robustesse d'un classificateur commun par sélection séquentielle des régions informatives.

## Équipe et branches
| Responsable | Branche | Périmètre |
| --- | --- | --- |
| Gémima | R1-reinforce | REINFORCE, coordination, intégration |
| Aminata | R2-data-classifier | Dataset et CNN de référence |
| Elias | R3-environment-dqn | Gymnasium, tests de l'environnement, DQN comparatif facultatif |
| Omar | R4-sarsa-evaluation | Évaluation REINFORCE, robustesse, MVP Streamlit, SARSA comparatif facultatif |

Développement sur les branches de rôle, PR vers dev après tests/revue ; main réservé à la version stable. Consigne orale de l'enseignante confirmée par Gémima le 08/12/2026 : le groupe a choisi exclusivement le sujet 2, REINFORCE. DQN et SARSA ne sont pas des sujets du groupe ni des livrables obligatoires ; ils peuvent servir de comparateurs secondaires si le temps le permet. Priorité absolue : CNN seul vs CNN + REINFORCE, robustesse et MVP.

## Données
Intel Image Classification : https://www.kaggle.com/datasets/puneet6060/intel-image-classification
Conserver le test officiel, créer une validation stratifiée du train. Perturbations synthétiques et test externe facultatif documentés dans [le cadrage](docs/PROJECT_SCOPE.md). Aucun secret ni dataset brut dans Git.

## Démarrage (environnement proposé)
Python 3.11, environnement virtuel. Installer les dépendances avec `python -m pip install -r requirements.txt`. Choisir la distribution PyTorch adaptée au matériel. Les versions et commandes finales seront figées après validation technique. Le code de l'agent, les modèles entraînés et les scripts d'exécution ne sont pas encore disponibles.

## Organisation
- [Cadrage](docs/PROJECT_SCOPE.md)
- [Contrat technique commun](docs/INTERFACES.md)
- [Données](data/README.md)
- [Issues](https://github.com/GemimaOndele/Reinforcement-Learning-Project/issues)

## Livrable
Rapport PDF avec captures, code et scripts, sources complètes et vidéo MP4 dans un ZIP. Pas de soutenance. Gel du code visé le 19/12, recette le 23/12, soumission au plus tard le 24/12/2026.

**État : initialisation. Aucun résultat expérimental annoncé.**
