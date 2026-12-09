# Implémentation REINFORCE — R1

## Contrat et responsabilités

Cette implémentation suit docs/INTERFACES.md : observation RGB uint8, 224×224×3, six actions discrètes dans l'ordre haut, bas, gauche, droite, réduction, STOP. Elle n'implémente pas l'environnement ni le CNN : elle consomme l'API Gymnasium reset()/step() et la récompense fournie par l'environnement commun. Aucun label n'est passé à l'agent.

## Modules

- src/agents/reinforce.py : politique CNN catégorielle, sélection d'action, retours actualisés, mise à jour REINFORCE, sauvegarde/chargement.
- src/training/reinforce.py : collecte d'épisodes, entraînement par lots on-policy avec callback de validation, et évaluation déterministe sans mise à jour.
- scripts/train_reinforce.py : runner reproductible avec validation périodique, CSV et sauvegarde du meilleur checkpoint.
- scripts/plot_reinforce.py : courbes d'entraînement, récompense de validation et taux d'action STOP à partir des métriques CSV.
- tests/test_reinforce.py : 17 fonctions de test (20 cas avec paramétrage) couvrant les retours, les hyperparamètres, les actions, la mise à jour, la sauvegarde, la collecte Gymnasium (terminated/truncated), les lots, l'évaluation déterministe, les longueurs variables, le callback, le runner complet et les moyennes glissantes.

La politique échantillonne une action pendant l'entraînement. Pour une évaluation reproductible sans mise à jour des poids, utiliser `evaluate_reinforce(env, agent, episodes=..., seed=...)` depuis `src.training` ; la fonction utilise `deterministic=True` et renvoie des journaux `EpisodeLog`.

## Utilisation

    from src.agents import ReinforceAgent, ReinforceConfig
    from src.training import train_reinforce

    agent = ReinforceAgent(ReinforceConfig(
        learning_rate=1e-4, gamma=0.99, device="cuda"
    ))
    logs = train_reinforce(env, agent, episodes=1000, batch_size=8, seed=42)
    agent.save("checkpoints/reinforce.pt")

L'objet env doit respecter le contrat Gymnasium commun. Le classificateur doit être chargé et figé par l'environnement ; le reward peut dépendre de la vraie classe uniquement sur les épisodes d'entraînement, jamais pour guider l'agent en validation/test.

## Tests

    python -m pip install -r requirements.txt
    python -m pytest tests/test_reinforce.py -q

Les tests d'intégration utilisent un environnement Gymnasium factice et des observations synthétiques ; ils vérifient le protocole reset/step, les épisodes terminés et les lots complets/partiels. Ils valident le code de l'agent mais ne constituent pas une expérience scientifique et ne démontrent aucun gain de classification. Les résultats Intel Image Classification nécessitent le dataset, le checkpoint CNN commun et l'environnement intégré.

## Limites d'intégration

- Le module suppose des observations RGB et un espace d'action Discrete(6), conformément au contrat commun.
- Le comportement des actions aux bords, le pas de déplacement, la fenêtre initiale et la taille minimale relèvent de l'environnement.
- Le calcul de récompense relève de l'environnement et doit appliquer la règle anti-fuite de labels.
- Les hyperparamètres sont des valeurs initiales, à sélectionner sur validation seulement.


## État de l'intégration au 8 décembre 2026

- La boucle d'entraînement utilise l'API Gymnasium standard `reset(seed=...)` et `step(action)`, et distingue `terminated` de `truncated`.
- Les tests vérifient maintenant la collecte d'un épisode, la reproductibilité des seeds transmises à `reset` et la mise à jour du dernier lot même s'il est incomplet.
- L'intégration avec l'environnement de production reste en attente : la branche `dev` consultée ne contient pas encore de module `src/environment`. Aucun fichier appartenant à l'environnement d'Elias ou au CNN d'Aminata n'a été modifié.
- La CI GitHub a validé les versions antérieures des tests. La CI du runner d'expériences et des derniers tests doit être vérifiée sur le dernier commit avant fusion.
- Aucun entraînement sur Intel Image Classification ni aucune comparaison CNN seul / CNN + REINFORCE n'est revendiqué à ce stade : il faut d'abord disposer de l'environnement partagé, du CNN figé et des données accessibles.


L'évaluation déterministe est une brique d'inférence de la politique ; les métriques de classification (accuracy, précision, rappel, F1 macro) doivent être calculées par le protocole d'évaluation commun à partir des prédictions du CNN et des labels réservés aux métriques, jamais transmis à l'agent.


## Runner d'expériences R1

Le runner `scripts/train_reinforce.py` accepte des factories Gymnasium d'entraînement et de validation. Après un nombre configurable de mises à jour, il exécute une validation déterministe sur des seeds fixes, journalise la longueur moyenne et le taux d'action STOP, et sauvegarde un checkpoint candidat à chaque validation ainsi que le checkpoint final. Par défaut, la récompense de validation n'est pas utilisée pour choisir le modèle : le checkpoint doit être sélectionné à partir des métriques de classification de validation calculées hors agent, les labels n'étant jamais transmis à la politique. L'option `--validation-reward-is-label-free` n'autorise une sélection par récompense que si celle-ci est garantie indépendante des labels. Le script `scripts/plot_reinforce.py` produit les courbes train et taux STOP ; la courbe de récompense de validation n'apparaît que si cette métrique est explicitement autorisée.
