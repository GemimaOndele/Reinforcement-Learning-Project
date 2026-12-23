# SceneFocus AI — Full-stack
React/TypeScript frontend and FastAPI backend. Streamlit remains the fallback.
## Local Windows PowerShell
From repository root:
```powershell
python -m pip install -r requirements.txt -r webapp/requirements.txt
Push-Location webapp/frontend
npm install
npm run build
Pop-Location
python -m uvicorn webapp.api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000.
Set SCENEFOCUS_CNN, SCENEFOCUS_POLICY, SCENEFOCUS_SELECTION to verified local artifact paths. Set DATABASE_URL only for authorized PostgreSQL storage; never commit credentials. SCENEFOCUS_RESULTS points to offline scientific artifacts. Missing checkpoints disable inference rather than generating predictions. A missing database leaves session history available.
## Container
From repository root: docker build -f webapp/Dockerfile -t scenefocus-web .
Mount verified artifacts read-only and set their paths via environment variables. Do not expose an unauthenticated public inference service without rate limits and resource controls.
## Acceptance
Build frontend, check /healthz and /api/status, reject malformed images, run real CNN and RL inference, compare ROI coordinates against source images, restore private history using a recovery key, verify R4 schema against actual artifacts, test mobile layout and record demonstration. CI smoke tests alone do not certify these checks.

## Retrieve the scientific release (Windows PowerShell)
Use a **successful** V2 workflow run only. The run ID must be verified before downloading; never mix artifacts from different runs.
```powershell
$repo = "GemimaOndele/Reinforcement-Learning-Project"
$run = Read-Host "Successful V2 workflow run ID"
$info = gh run view $run -R $repo --json conclusion,headBranch,workflowName | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $info.conclusion -ne "success" -or $info.headBranch -ne "integration-v2-exploration" -or $info.workflowName -ne "SceneFocus exploration v2") { throw "Not a successful V2 scientific run" }
$dest = Join-Path (Get-Location) "release-artifacts/$run"
if (Test-Path $dest) { throw "Destination already exists; use a clean directory" }
gh run download $run -R $repo -D $dest
if ($LASTEXITCODE -ne 0) { throw "Artifact download failed" }
& "$PWD/webapp/verify-release.ps1" -ArtifactRoot $dest
$env:SCENEFOCUS_CNN = Join-Path $dest "v2-cnn-frozen/resnet18_best.pt"
$freeze = Get-Content (Join-Path $dest "v2-validation-freeze/frozen_selection.json") -Raw | ConvertFrom-Json
$seed = $freeze.selected_seed
$env:SCENEFOCUS_POLICY = Join-Path $dest "v2-policy-seed-$seed/best_reinforce_checkpoint.pt"
$env:SCENEFOCUS_SELECTION = Join-Path $dest "v2-policy-seed-$seed/validation_selection.json"
$env:SCENEFOCUS_RESULTS = $dest
foreach ($p in @($env:SCENEFOCUS_CNN,$env:SCENEFOCUS_POLICY,$env:SCENEFOCUS_SELECTION)) { if (!(Test-Path $p)) { throw "Missing artifact: $p" } }
$m = Get-Content $env:SCENEFOCUS_SELECTION -Raw | ConvertFrom-Json
if ($m.test_used_for_selection -ne $false -or (Get-FileHash $env:SCENEFOCUS_CNN -Algorithm SHA256).Hash -ne $m.classifier_sha256 -or (Get-FileHash $env:SCENEFOCUS_POLICY -Algorithm SHA256).Hash -ne $m.selected_policy_sha256) { throw "Checkpoint provenance verification failed" }
```
The demonstration uses the policy selected by the validation-only freeze, never by test accuracy. Keep all three seeds for the scientific report. After starting the API, verify /readyz and /api/status before recording the demo. Do not commit the downloaded release artifacts or workspace keys.

## Render migration gate
The existing trained candidate service runs Streamlit from integration-candidate with automatic deployment disabled. Preserve it until the full-stack candidate passes real inference acceptance. Do not switch its branch or startup command merely because the web smoke CI passes.
For a separate candidate deployment use the repository root as Docker build context, webapp/Dockerfile, and /healthz for process health. Supply verified model artifacts through an authorized provisioning mechanism; the Dockerfile does not embed them. Require /readyz HTTP 200 and /api/status full mode before advertising inference. Verify memory usage under the free-plan limit and reject public rollout if resource or access controls are insufficient. Keep the existing service available as rollback; do not upgrade to a paid plan without approval.

## Trained-model CI evidence
Run [50534209929](https://github.com/GemimaOndele/Reinforcement-Learning-Project/actions/runs/50534209929) passed all five jobs (web, container, persistence, release-scripts, trained-inference) at commit `9acb9ec986549267c62332bee6c7e10d6ab14527`. The trained-inference job verifies frozen checkpoint hashes and executes the actual CNN and validation-selected policy through FastAPI on a synthetic image. This is functional evidence, not a test-set accuracy result or a public deployment acceptance. The scientific source run is `50508793774`; final release still requires its successful completion and aggregate verification.

## Repeat trained-model acceptance
The web workflow accepts an optional `scientific_run_id` on manual dispatch. Ordinary pushes run software checks without relying on expiring scientific artifacts. To repeat real checkpoint inference after the scientific run completes, use:
```powershell
$run = Read-Host 'Scientific run ID'
gh workflow run scenefocus-web.yml -R GemimaOndele/Reinforcement-Learning-Project --ref integration-v2-exploration -f "scientific_run_id=$run"
```
Check the trained-inference job separately; a skipped job is not evidence of trained-model acceptance.

## GPU fallback policy
Keep the active CPU evaluation running. For future R4 retries, Kaggle or Colab GPU may be used with the same frozen CNN, policy, manifest, official test split, perturbation seeds and evaluation arguments. Record the source commit, checkpoint hashes, device and library versions. Compare a small CPU/GPU parity sample before full evaluation; report latency separately by device. Do not select policies using test metrics. GCP GPU provisioning requires verified quota and explicit cost approval; no paid resources are assumed. Keep external results separate from the original Actions run until provenance and completeness are verified.

## Simulation automatique (V2)

Ouvrir **Simulation** depuis le menu. Sélectionner une ou plusieurs images et les
scénarios (original, flou, luminosité +/−, bruit, contraste, occultation, JPEG),
puis cliquer sur **Lancer la simulation**. Chaque combinaison déclenche une
véritable requête NDJSON vers FastAPI avec les pixels transformés côté serveur.
Le CNN et REINFORCE reçoivent la même entrée. Le cadre et le zoom suivent les
fenêtres du moteur ; le rythme de présentation est distinct de la latence mesurée.
Les KPI et le tableau comparatif se mettent à jour à chaque résultat. Export JSON
disponible. Arrêter termine l'essai en cours puis empêche les suivants.

La galerie de base contient six images synthétiques originales ; `INTEL_ROOT`
permet d'ajouter des images du test officiel depuis un dataset local autorisé.
Ces essais interactifs ne constituent pas une mesure d'accuracy scientifique.
La CI de livraison teste plusieurs images et scénarios, rejette une image
corrompue, exporte les résultats et enregistre la véritable interface en MP4.
