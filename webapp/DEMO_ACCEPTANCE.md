# SceneFocus AI — Recette et démonstration (RL-31 / RL-32)

## Préconditions
- Construire le frontend et démarrer FastAPI selon webapp/README.md.
- Installer les checkpoints CNN et REINFORCE et le rapport de sélection correspondant.
- Vérifier /healthz (200), /readyz (200, mode full) et /api/status.
- Ne pas présenter le mode CNN seul comme une démonstration REINFORCE.

## Scénario vidéo (3 à 5 minutes)
1. Ouvrir le dashboard et expliquer les KPI calculés sur les analyses réelles.
2. Charger une image de test autorisée, lancer l'analyse, comparer CNN et REINFORCE.
3. Lire, mettre en pause et parcourir la trajectoire réelle des régions d'intérêt.
4. Montrer les probabilités, les alertes et les limites de la confiance.
5. Ouvrir le laboratoire avec les résultats R4 réellement produits.
6. Exporter CSV et JSON, vérifier la restauration de l'historique privé si PostgreSQL est configuré. Ne jamais afficher la clé de récupération dans la vidéo.
7. Présenter les limites scientifiques, même si REINFORCE ne dépasse pas le CNN.

## Preuves à conserver
- Captures du dashboard, de l'analyse, de la trajectoire et du laboratoire.
- SHA du code, empreintes des modèles, liens GitHub Code / Projects / Actions.
- Résultats des trois seeds et protocole de sélection sans utilisation du test.
- Rapport PDF, code et scripts, vidéo MP4 et instructions de reproduction.
- Vérifier l'ouverture du ZIP et du PDF sur une autre machine. Exclure secrets, environnements virtuels, caches et clés privées.

Ne clôturer RL-31 qu'après lecture de la vidéo réelle. Ne clôturer RL-32 qu'après contrôle du ZIP et confirmation de soumission.
