# Contrat technique commun — proposition à valider par les quatre membres

- Dataset : classes dans l'ordre alphabétique buildings, forest, glacier, mountain, sea, street ; confirmer et sauvegarder le mapping. Split train/validation stratifié, test officiel intact. Seed initiale 42.
- Classificateur : même checkpoint figé pour tous les agents ; fonction predict(image RGB) -> probabilités sur six classes. Prétraitement unique et normalisation documentée. Ne pas transmettre de label à l'agent.
- Gymnasium : observation RGB uint8 (224, 224, 3), Discrete(6), actions 0 haut, 1 bas, 2 gauche, 3 droite, 4 réduction, 5 STOP. Fenêtre initiale et pas à tester ; limites strictes, taille minimale, max_steps proposé 10. Reset/step compatibles Gymnasium. STOP = terminated ; limite = truncated. Trajectoire de fenêtres et scores dans info, sans vérité terrain exploitable par la politique.
- Reward d'entraînement proposée : différence de probabilité de la vraie classe moins coût par étape, bonus terminal de classification correcte à calibrer. Au test, aucune étiquette ne guide les actions ni les arrêts ; métriques calculées hors ligne.
- REINFORCE, DQN, SARSA : interface commune act(observation), sauvegarde/chargement, boucle de train propre à chaque méthode. Contrôles CNN image entière, recadrage central/aléatoire si possible.
- Évaluation : même split, classificateur, politique d'arrêt et budget d'interactions documentés ; validation pour les réglages, test final verrouillé. Accuracy, precision/recall/F1 macro, reward, convergence, interactions, temps et matériel. Journal CSV/JSON avec seed, config et commit.
- MVP : import d'images, prédictions réelles, trajectoire, ROI, comparaison et export. Pas de scores simulés dans la version finale.
- Répertoires : src/data, src/models, src/environment, src/agents, src/training, src/evaluation, scripts, tests, results, demo, docs.
