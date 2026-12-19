"""Same-origin SceneFocus API; only verified checkpoints are served."""
import os
import json
from pathlib import Path
from functools import lru_cache
from threading import Lock, BoundedSemaphore
from PIL import Image
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Header
from fastapi.staticfiles import StaticFiles
from src.scenefocus.inference import InferenceService, decode_image, flag_result, sha256_file, MAX_BYTES, CLASSES

ROOT = Path(__file__).resolve().parents[1]
CNN = Path(os.getenv("SCENEFOCUS_CNN", str(ROOT / "outputs/resnet18_best.pt")))
POLICY = Path(os.getenv("SCENEFOCUS_POLICY", str(ROOT / "results/reinforce/seed42/best_reinforce_checkpoint.pt")))
REPORT = Path(os.getenv("SCENEFOCUS_SELECTION", str(POLICY.parent / "validation_selection.json")))
from src.scenefocus.history import HistoryStore, new_key, key_hash

store = HistoryStore(os.environ['DATABASE_URL']) if os.getenv('DATABASE_URL') else None
app = FastAPI(title="SceneFocus AI")
lock = Lock()
inference_slots = BoundedSemaphore(2)

@lru_cache(maxsize=4)
def verified(path, stamp):
    return sha256_file(path)

def digest(path):
    return verified(str(path), path.stat().st_mtime_ns)

def state():
    if not CNN.is_file():
        return "absent"
    try:
        meta = json.loads(REPORT.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            return "cnn"
        if POLICY.is_file() and meta.get("test_used_for_selection") is False and meta.get("classifier_sha256") == digest(CNN) and meta.get("selected_policy_sha256") == digest(POLICY):
            return "full"
    except (OSError, ValueError, TypeError):
        pass
    return "cnn"

@lru_cache(maxsize=2)
def engine(cnn_hash, policy_hash):
    return InferenceService.from_paths(CNN, POLICY if policy_hash else None)

@app.get("/api/status")
def status():
    return {"mode": state(), "classes": CLASSES, "storage": "postgresql" if store else "session"}

@app.get("/readyz")
def readiness():
    with lock:
        mode = state()
        if mode == "absent":
            raise HTTPException(503, "CNN checkpoint unavailable")
        try:
            engine(digest(CNN), digest(POLICY) if mode == "full" else None)
        except (RuntimeError, ValueError, OSError):
            raise HTTPException(503, "Model loading failed")
    return {"status": "ready", "mode": mode}

@app.get("/healthz")
def health():
    return {"status": "alive"}

@app.post("/api/workspaces")
def workspace():
    return {"key": new_key()}

@app.get("/api/history")
def history(x_workspace_key: str = Header(...)):
    try:
        key_hash(x_workspace_key)
    except ValueError:
        raise HTTPException(400, "Invalid workspace key")
    if not store:
        raise HTTPException(503, "Persistent storage not configured")
    try:
        store.initialize()
        return {"records": store.recent(x_workspace_key)}
    except Exception:
        raise HTTPException(503, "Persistent storage unavailable")

@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), steps: int = Form(10), threshold: float = Form(.6), x_workspace_key: str | None = Header(None)):
    if not 1 <= steps <= 10 or not 0 <= threshold <= 1:
        raise HTTPException(422, "Invalid analysis settings")
    if x_workspace_key is not None:
        try:
            key_hash(x_workspace_key)
        except ValueError:
            raise HTTPException(400, "Invalid workspace key")
    if not inference_slots.acquire(blocking=False):
        file.file.close()
        raise HTTPException(429, "Inference busy; retry later", headers={"Retry-After": "5"})
    try:
        try:
            image = decode_image(file.file.read(MAX_BYTES + 1))
        except (ValueError, OSError, Image.DecompressionBombError):
            raise HTTPException(400, "Invalid image")
        finally:
            file.file.close()
        with lock:
            mode = state()
            if mode == "absent":
                raise HTTPException(503, "CNN checkpoint unavailable")
            try:
                result = engine(digest(CNN), digest(POLICY) if mode == "full" else None).analyze(image, max_steps=steps)
            except (RuntimeError, ValueError, OSError):
                raise HTTPException(503, "Inference unavailable")
    finally:
        inference_slots.release()
    record = {"result": result, "width": image.width, "height": image.height, "reasons": flag_result(result, threshold)}
    persisted = False
    if store and x_workspace_key:
        try:
            store.initialize()
            store.append(x_workspace_key, record)
            persisted = True
        except Exception:
            pass
    return {**record, "persisted": persisted}

@app.get("/api/science")
def science():
    root = Path(os.getenv("SCENEFOCUS_RESULTS", str(ROOT / "results")))
    runs = []
    # GitHub Actions downloads each seed into its artifact-named directory.
    paths = set(root.glob("r4/seed_*/r4_summary.json"))
    paths.update(root.glob("v2-r4-test-seed-*/r4_summary.json"))
    paths.update(root.glob("r4-artifacts/v2-r4-test-seed-*/r4_summary.json"))
    seen = set()
    for path in sorted(paths):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            meta = data["meta"]
            seed = meta.get("policy_seed")
            if seed not in (42, 43, 44) or meta.get("split") != "test" or seed in seen:
                continue
            rows = []
            for condition, metrics in data["conditions"].items():
                for method, val in metrics["methods"].items():
                    rows.append({"condition": condition, "method": method,
                                 "accuracy": val["accuracy"], "macro_f1": val["macro_f1"],
                                 "latency_ms": val["mean_latency_ms"]})
            runs.append({"seed": f"seed_{seed}", "rows": rows})
            seen.add(seed)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return {"runs": runs, "source": "offline R4 artifacts"}

dist = ROOT / "webapp/frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
