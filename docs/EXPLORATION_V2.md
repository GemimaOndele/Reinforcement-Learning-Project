# Exploration v2 — candidat non fusionné

Sources R2 84437d0e01c6ad3ad8435d75c63d6fac0bd04e7e, R3 221f4c56e3881c8c8c70632b0ceda8e615edcd6d, R4 7537fc8c495875474628cb3b05e6c1303a31d43a. La version stable 48cb6eed5e58cf708eaf1a4a9449c6d8e0a8d894 et le déploiement ne sont pas modifiés. Bonus entropie 0.01, masques conservés avec les trajectoires, masques géométriques identiques en train/validation/R4/application. STOP initial interdit si un déplacement réel est possible ; plein cadre implique initialement SHRINK seul. La sélection de la meilleure ROI se fait par confiance maximale même en train ; les labels servent uniquement à la récompense train. Récompense dense différentielle, bonus terminal relatif à la correction/dégradation face au plein cadre, y compris au budget maximal. Conservation du plein cadre si aucune région n'augmente la confiance. Le bonus d'entropie ne garantit pas une amélioration d'accuracy. Contrôles central/aléatoire restent 75 %. Les résultats test déjà observés ont motivé cette itération : nouvelle évaluation Intel exploratoire, confirmation indépendante souhaitable. Les PR d'origine et le candidat nécessitent des revues humaines.


## Ablation reproductible du ratio initial

Le runner `scripts/run_reinforce_intel.py` expose désormais `--initial-window-ratio`. Sans option, V1 conserve 0.75 et V2 utilise 1.0. La valeur effective est transmise à la fois aux factories train et validation et apparaît dans `validation_selection.json` sous `environment_kwargs.initial_window_ratio`. Pour comparer les deux réglages, lancer deux expériences séparées avec le même manifeste, checkpoint CNN, seeds et budgets, en changeant uniquement le ratio. Ne pas comparer des politiques entraînées sur des manifests ou checkpoints différents.


## Résultats V2 observés (run 50548364859) et interprétation R4

Source : run [50548364859](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50548364859), export `docs/bi/SceneFocus_R4_scientific.csv`, journaux des jobs `reinforce` et `freeze`. Aucun réentraînement pour cette analyse.

- **Stratégie constante.** Les trois seeds (42, 43, 44) choisissent DOWN comme première action sur 100 % des images de validation puis STOP (2,0 pas). Les prédictions sont identiques entre seeds sur la validation et sur toutes les conditions du test. Le comportement équivaut à une règle fixe : comparer l'image entière et la fenêtre basse de 75 %, garder la plus confiante. Le contrôle de diversité (≥ 5 % d'actions directionnelles, ≥ 3 ROI finales) est satisfait par une action constante et ne détecte pas ce cas.
- **Écart-type nul.** Le « ± 0,00 » entre seeds vient de politiques équivalentes ; la dispersion entre seeds n'est pas mesurable avec ces trois entraînements.
- **Images propres (test, 3 000 images).** CNN 92,77 %, REINFORCE 92,90 %, recadrage central 92,77 %, grille à confiance maximale 92,60 %, oracle (non déployable) 98,70 %. L'écart de +0,13 point correspond à 4 images nettes : même si les 4 changements étaient tous favorables, le test exact de McNemar donnerait p = 0,125. L'écart n'est pas significatif ; REINFORCE fait 4 appels CNN par image contre 1.
- **Robustesse.** REINFORCE fait mieux que le CNN avec l'occultation 0,15 (+0,93 point) et les distracteurs (+31 et +20 points, mais moins bien que le recadrage central : +35,2 et +28,9), l'égale avec la luminosité 0,4 et lui est inférieur ailleurs (flou 3 : −5,4 ; bruit 35 : −8,7). La conservation du plein cadre limite les pertes face aux recadrages fixes ; c'est une propriété de l'environnement, pas une preuve d'apprentissage.
- **Conclusion.** REINFORCE V2 n'améliore pas significativement le CNN sur images propres. Résultat négatif valide, cohérent avec la V1 (STOP immédiat, 90,97 % contre 93,03 %). Piste après le rendu : comparer à une baseline sans RL « confiance maximale entre image entière et fenêtre basse », qui donnerait ici les mêmes chiffres.


## Provenance du rapport PDF — run 50877667671

Le rapport PDF de la consolidation finale est généré à partir du run [50877667671](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50877667671) (workflow « SceneFocus exploration v2 », run 30, terminé avec succès le 22/12/2026). Ce run possède les artefacts `v2-r4-test-seed-42`, `v2-r4-test-seed-43`, `v2-r4-test-seed-44` et `v2-r4-multi-seed-summary`.

Les tableaux scientifiques et l'export BI cités dans la section précédente restent issus du run [50548364859](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50548364859) (run 24). Les deux identifiants désignent donc des exécutions distinctes : ne pas attribuer automatiquement les valeurs du CSV au run 50877667671 ni présenter les résultats comme comparés à l'identique. La revue R4 signale que le CNN et le manifeste sont identiques, que les seeds 42 et 44 ont été réutilisées et que la seed 43 a été réentraînée ; les trois seeds conservent la stratégie DOWN sur 100 % des images. Une comparaison directe des fichiers de résultats des deux runs reste nécessaire avant d'affirmer l'identité de toutes les métriques.
