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
