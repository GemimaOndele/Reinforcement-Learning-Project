# SceneFocus AI — Cadrage validé par Gémima — sujet 2 REINFORCE
ECE MSc2 IA — Sujet 2 REINFORCE — Rendu 24/12/2026, sans soutenance.

## Cas métier
Assistant de tri et de contrôle des photos de missions d'observation et d'inspection de terrain (caméras au sol, robots mobiles ou opérateurs). Une équipe reçoit des photos mélangées et doit les classer dans les dossiers bâtiments, forêt, glacier, montagne, mer, rue. Le système propose une catégorie et signale les images à vérifier, notamment si la catégorie attendue pour une mission diffère de la prédiction ou si le score est faible. Il montre la région sélectionnée par REINFORCE. Il ne valide ni la localisation GPS, ni la sécurité, ni la navigation autonome, ni la présence de dégâts.

## Question scientifique
La sélection séquentielle des régions par REINFORCE améliore-t-elle la classification et la robustesse aux perturbations par rapport au même CNN sur l'image complète ?

## Données
- Intel Image Classification : dataset principal imposé, test officiel conservé, validation stratifiée du train, manifeste et seed.
- Images synthétiques dérivées du train : flou, luminosité, occultations partielles et distracteurs. Perturbations du test utilisées uniquement pour une évaluation de robustesse distincte ; pas de fuite ni de recadrage détruisant la classe.
- Optionnel : petit jeu externe de scènes réelles (Places365 ou SUN397, selon accès et conditions de licence), six classes alignées et vérifiées manuellement, sans doublons connus ; réservé au test externe. Documenter provenance et limites de domaine.
- Ne pas publier des données, identifiants ou images dont les droits ne permettent pas la redistribution.

## Méthode
Classificateur commun pré-entraîné puis adapté aux six classes et figé. Gymnasium, six actions (haut/bas/gauche/droite/réduction/STOP), observation RGB 224×224. Selon la consigne orale de l'enseignante rapportée par Gémima le 08/12/2026, REINFORCE est le seul algorithme RL choisi. DQN et SARSA sont uniquement des comparateurs facultatifs, à écarter si leur réalisation compromet le cœur du projet. Reward dépendante du label uniquement durant l'entraînement ; pas de label pour guider les actions/arrêt à l'évaluation. Comparer obligatoirement CNN seul et CNN + REINFORCE sur les mêmes données ; ajouter recadrage central/aléatoire comme contrôles simples, puis éventuellement DQN/SARSA sous budget documenté. Mesurer accuracy, F1 macro, précision/rappel, convergence, nombre d'actions, latence, coût et erreurs. Ne pas supposer de gain avant expérimentation.

## MVP proposé (Streamlit)
1. Import d'une ou plusieurs photos, catégorie attendue facultative.
2. Prédiction CNN image entière et prédiction REINFORCE ; fenêtre et trajectoire visibles.
3. Catégorie proposée, score (non assimilé à une fiabilité garantie), désaccord ou faible score à vérifier.
4. Tableau de tri des photos et export CSV ; validation humaine.
5. Démo sur images normales et perturbées, exemples de succès et d'échec.
Priorité : algorithme, comparaison reproductible et démonstration ; pas de robot physique, de cloud payant ou de système de sécurité.

## Rendu
Rapport PDF avec captures, code et scripts, sources et tests, vidéo MP4 de démonstration et archive ZIP. Objectif de gel du code 19/12, recette 23/12, soumission au plus tard 24/12.
