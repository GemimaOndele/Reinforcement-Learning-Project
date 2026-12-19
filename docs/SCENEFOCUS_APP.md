# SceneFocus AI — application réelle

Cette branche contient le frontend Streamlit et le service d'inférence. La maquette indépendante est dans docs/prototype/index.html. Elle n'effectue aucune inférence. L'application est destinée au tri des six classes Intel, pas à la détection de défauts ni à la certification de sécurité.

## Démarrage

Depuis la racine du dépôt intégré (R1, R2, R3 et application fusionnés après revues) :

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Ouvrir http://localhost:8501. Sans poids, la navigation et les perturbations sont utilisables mais les analyses IA sont bloquées. Avec uniquement le CNN, classification réelle sans RL. Avec le CNN, la politique et le rapport de sélection compatibles, comparaison réelle. L'application charge exclusivement les fichiers locaux fournis par l'équipe (pas d'upload de checkpoints par l'utilisateur).

Chemins par défaut :
- outputs/resnet18_best.pt
- results/reinforce/seed42/best_reinforce_checkpoint.pt
- results/reinforce/seed42/validation_selection.json
- results/reinforce/*/run_config.json et CSV associés
- outputs/test_metrics.json

Variables : SCENEFOCUS_CNN, SCENEFOCUS_POLICY, SCENEFOCUS_SELECTION, SCENEFOCUS_RESULTS. L'intégrité des deux checkpoints est vérifiée contre le rapport de sélection pour activer le mode RL. Une empreinte conforme ne prouve pas à elle seule que les poids sont entraînés : l'équipe doit fournir les artefacts scientifiques vérifiés. Les sources R1/R2/R3 ne sont pas dupliquées dans cette branche. Le workflow d'intégration les importe temporairement depuis des commits épinglés pour tester le câblage, pas pour établir des performances.

## Utilisation
1. Importer jusqu'à 20 photos JPEG/PNG/WebP, 15 Mo chacune.
2. Choisir le seuil de revue, la scène attendue (facultative) et le budget de 1 à 10 actions. Le label attendu ne guide jamais le modèle.
3. Analyser, comparer les probabilités, examiner la trajectoire et exporter JSON.
4. Tester une perturbation synthétique sur une image.
5. Lire les métriques scientifiques réellement disponibles dans les fichiers de résultats.
6. Exporter les métadonnées de la session en CSV.

Le seuil de revue est un choix opérationnel, pas une calibration ni une garantie de fiabilité. L'historique est en mémoire de session (pas de stockage durable ou multi-utilisateur). Les temps sont mesurés sur CPU ; ils ne sont pas un benchmark contrôlé. Le budget 10 correspond au contrat R3 ; pour la comparaison scientifique, reproduire exactement la configuration de l'entraînement. La ROI est celle effectivement retournée par l'environnement. Les scores de confiance ne sont pas des gains d'accuracy.

## Recette
```bash
python -m pytest -q tests/test_scenefocus_app.py
```
Le workflow dédié utilise des poids non entraînés et des images synthétiques pour vérifier le chargement, l'interface et les appels réels R1/R2/R3. Ces fixtures ne sont jamais livrées comme modèles opérationnels.

## Déploiement
Après intégration et publication des poids vérifiés, utiliser un hébergement Python compatible Streamlit et prévoir suffisamment de mémoire CPU pour PyTorch/ResNet18/REINFORCE. Ne pas exposer de photos sensibles sur une instance publique. Aucun service cloud payant créé. Pour une démonstration locale, la commande ci-dessus suffit ; pour une recette distante, vérifier l'accès HTTPS, les modèles, l'import, les trajectoires, les exports et les limites de mémoire.

## Critères de clôture
- CI app et intégration au vert sur le dernier commit.
- App avec les véritables poids et rapport de sélection.
- Recette fonctionnelle sur plusieurs images réelles, sans inventer de métriques.
- Revue Omar / équipe et fusion PR vers dev selon les protections.
- Captures, vidéo et ZIP final, 24/12/2026.
