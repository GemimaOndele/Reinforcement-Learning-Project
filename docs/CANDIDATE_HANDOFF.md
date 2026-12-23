# SceneFocus AI - dossier candidat

Ce dossier réunit le code, les poids réellement entraînés, les preuves, le complément scientifique PDF et la vidéo réelle sans narration. Il ne remplace pas le rapport collectif et n'est pas le ZIP final approuvé. Les PR #34-37 et le choix du manifeste candidat restent à valider par l'équipe. Ne pas soumettre tel quel sans revue.

Application : https://scenefocus-ai-trained-candidate.onrender.com
Prototype : https://scenefocus-ai-prototype.onrender.com
Entraînement : https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/48353560936
Recette HTTPS : https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/48382145497
Recette CI : https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/48382363918
CI intégrée : https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/48481310017
PostgreSQL : https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/48481310119

Après extraction, installer les dépendances Python et les versions consignées dans candidate/results/environment_versions.txt. Depuis la racine :
```bash
python scripts/verify_scientific_candidate.py candidate
export SCENEFOCUS_CNN="$PWD/candidate/models/resnet18_best.pt"
export SCENEFOCUS_POLICY="$PWD/candidate/models/best_reinforce_checkpoint.pt"
export SCENEFOCUS_SELECTION="$PWD/candidate/results/validation_selection.json"
mkdir -p outputs results/reinforce/seed42
cp candidate/results/test_metrics.json outputs/
cp candidate/results/reinforce_run/*.json results/reinforce/seed42/
cp candidate/results/reinforce_run/*.csv results/reinforce/seed42/
python -m streamlit run app/streamlit_app.py
```
DATABASE_URL est facultative en local, à configurer en secret si nécessaire. Ne jamais distribuer une chaîne de connexion ni une clé privée de récupération. Le dataset brut n'est pas inclus ; utiliser le dataset Intel officiel version 2 et le manifeste fourni. Les preuves PostgreSQL concernent une image synthétique QA ; les preuves scientifiques HTTPS des photos du test officiel.

Les fichiers sont contrôlables via MANIFEST_SHA256.txt. La décision finale sur les résultats, le rapport collectif et la fusion appartient au groupe.
