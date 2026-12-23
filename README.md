# SceneFocus AI — Reinforcement Learning Project

ECE Paris | MSc2 Intelligence Artificielle | Sujet 2 : REINFORCE | Rendu : 24/12/2026

Assistant de tri et de contrôle des photographies de missions d'inspection et d'observation de terrain. Le projet étudie si REINFORCE améliore la précision et la robustesse d'un classificateur commun par sélection séquentielle des régions informatives.

## Équipe et branches
| Responsable | Branche | Périmètre |
| --- | --- | --- |
| Gémima | R1-reinforce | REINFORCE, coordination, intégration |
| Aminata | R2-data-classifier | Dataset et CNN de référence |
| Elias | R3-environment-dqn | Environnement Gymnasium ; DQN facultatif après validation du socle REINFORCE |
| Omar | R4-sarsa-evaluation | Évaluation REINFORCE, robustesse et MVP Streamlit ; SARSA comparatif facultatif |

Développement sur les branches de rôle, PR vers dev après tests/revue ; main réservé à la version stable. Le périmètre pédagogique confirmé le 08/12/2026 est le sujet 2, REINFORCE. DQN et SARSA sont des comparateurs facultatifs, pas des livrables prioritaires.

## Environnement R3
Le socle Gymnasium de sélection de régions est dans src/environment/ : observations RGB 224×224, six actions, fenêtres bornées, reset/step, récompense sans label en validation/test et trajectoires dans info. La factory connecte le manifeste et le ResNet18 de R2. Voir docs/ENVIRONMENT.md.

## Données
Intel Image Classification : https://www.kaggle.com/datasets/puneet6060/intel-image-classification
Conserver le test officiel, créer une validation stratifiée du train. Perturbations synthétiques et test externe facultatif documentés dans docs/PROJECT_SCOPE.md. Aucun secret ni dataset brut dans Git.

## Démarrage
Python 3.11, environnement virtuel. Installer les dépendances avec python -m pip install -r requirements.txt. Choisir la distribution PyTorch adaptée au matériel.

## Organisation
- docs/PROJECT_SCOPE.md — cadrage
- docs/INTERFACES.md — contrat technique commun
- docs/ENVIRONMENT.md — environnement Gymnasium
- data/README.md — données
- GitHub Issues — tâches et critères d'acceptation

## Livrable
Rapport PDF avec captures, code et scripts, sources complètes et vidéo MP4 dans un ZIP. Pas de soutenance. Gel du code visé le 19/12, recette le 23/12, soumission au plus tard le 24/12/2026.
