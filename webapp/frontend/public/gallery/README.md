# Images intégrées de démonstration

Les six scènes de cette galerie sont des visuels photographiques synthétiques originaux,
générés pour SceneFocus AI le 20 décembre 2026. Elles ne proviennent pas du dataset
Intel et ne sont **pas des observations scientifiques**. Les intitulés décrivent
le contenu visé, pas une annotation de test. L'interface soumet leurs vrais pixels
aux véritables modèles entraînés et affiche leurs prédictions, même si elles
diffèrent du contenu visé. Aucune prédiction n'est simulée ou pré-enregistrée.

Si `INTEL_ROOT` pointe sur le dataset Intel local version 2 téléchargé selon ses
conditions d'utilisation, l'API présente également un exemple du test officiel
pour chacune des six classes disponibles. Le dataset brut n'est jamais commité.

Scénarios : original, flou gaussien (3 px), surexposition (1,8), sous-exposition
(0,4), bruit gaussien (35/255), occultation (30 %), compression JPEG (qualité 8),
contraste réduit (0,45, démonstration seulement). Les transformations sont
calculées côté serveur, puis encodées sans perte en PNG. Les deux algorithmes
reçoivent les mêmes pixels transformés, et REINFORCE peut sélectionner une
région. Les résultats scientifiques restent les évaluations complètes R4.
