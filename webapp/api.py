"""Same-origin SceneFocus API; only verified checkpoints are served."""
import os
import io
import json
from pathlib import Path
from functools import lru_cache
from threading import Lock, BoundedSemaphore, Thread
from queue import Queue
from PIL import Image, ImageEnhance, ImageOps
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Header
from fastapi.staticfiles import StaticFiles
from fastapi.responses import Response, StreamingResponse
from src.scenefocus.inference import InferenceService, decode_image, flag_result, sha256_file, MAX_BYTES, CLASSES, top1, validate_probabilities
from src.evaluation.perturbations import apply_perturbation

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


@app.post("/api/analyze/live")
def analyze_live(file: UploadFile = File(...), steps: int = Form(10), threshold: float = Form(.6), x_workspace_key: str | None = Header(None)):
    """Stream real inference stages and each Gymnasium action as NDJSON."""
    if not 1 <= steps <= 10 or not 0 <= threshold <= 1:
        file.file.close()
        raise HTTPException(422, "Invalid analysis settings")
    if x_workspace_key is not None:
        try:
            key_hash(x_workspace_key)
        except ValueError:
            file.file.close()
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
    except Exception:
        inference_slots.release()
        raise

    events = Queue()
    def emit(kind, **payload):
        events.put({"type": kind, **payload})

    class LiveClassifier:
        def __init__(self, base):
            self.base = base
            self.first = True
        def __getattr__(self, name):
            return getattr(self.base, name)
        def predict(self, *args, **kwargs):
            result = self.base.predict(*args, **kwargs)
            if self.first:
                self.first = False
                emit("baseline", prediction=top1(validate_probabilities(result)))
            return result

    class LiveEnvironment:
        def __init__(self, base):
            self.base = base
        def __getattr__(self, name):
            return getattr(self.base, name)
        def publish(self, info):
            last = info["trajectory"][-1]
            emit("frame", frame={"step": int(last["step"]), "action": str(last["action"]),
                                 "window_xyxy": list(map(int, last["window_xyxy"])),
                                 "score": float(last["score"]) if "score" in last else None})
        def reset(self, *args, **kwargs):
            obs, info = self.base.reset(*args, **kwargs)
            self.publish(info)
            return obs, info
        def step(self, action):
            result = self.base.step(action)
            self.publish(result[-1])
            return result

    def work():
        try:
            emit("started", width=image.width, height=image.height)
            with lock:
                mode = state()
                if mode == "absent":
                    emit("error", message="Modèles indisponibles.")
                    return
                source = engine(digest(CNN), digest(POLICY) if mode == "full" else None)
                factory = (lambda **kwargs: LiveEnvironment(source.env_factory(**kwargs))) if source.agent is not None else None
                live = InferenceService(LiveClassifier(source.classifier), source.agent, factory, source.provenance)
                result = live.analyze(image, max_steps=steps)
            record = {"result": result, "width": image.width, "height": image.height,
                      "reasons": flag_result(result, threshold)}
            persisted = False
            if store and x_workspace_key:
                try:
                    store.initialize()
                    store.append(x_workspace_key, record)
                    persisted = True
                except Exception:
                    pass
            emit("complete", analysis={**record, "persisted": persisted})
        except Exception:
            emit("error", message="Analyse interrompue : inférence indisponible.")
        finally:
            inference_slots.release()
            events.put(None)
    def stream():
        while True:
            event = events.get()
            if event is None:
                break
            yield json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"
    try:
        Thread(target=work, daemon=True).start()
    except Exception:
        inference_slots.release()
        raise HTTPException(503, "Inference unavailable")
    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

@app.get("/api/science")
def science():
    root = Path(os.getenv("SCENEFOCUS_RESULTS", str(ROOT / "results")))
    paths = set(root.glob("r4/seed_*/r4_summary.json"))
    paths.update(root.glob("v2-r4-test-seed-*/r4_summary.json"))
    paths.update(root.glob("r4-artifacts/v2-r4-test-seed-*/r4_summary.json"))

    expected_seeds = [42, 43, 44]
    reports = {}
    reference_provenance = None
    provenance_errors = []
    duplicate_conflict = False

    for path in sorted(paths):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            meta = data["meta"]
            seed = meta.get("policy_seed")
            if seed not in expected_seeds or meta.get("split") != "test":
                continue

            provenance = (
                meta.get("classifier_sha256"),
                meta.get("manifest_sha256"),
                meta.get("split"),
                meta.get("images"),
            )
            if not provenance[0] or not provenance[1] or not isinstance(provenance[3], int):
                provenance_errors.append(f"missing provenance fields in {path}")
                continue
            if reference_provenance is None:
                reference_provenance = provenance
            elif provenance != reference_provenance:
                provenance_errors.append(f"inconsistent model/dataset provenance in {path}")
                continue

            if seed in reports:
                if reports[seed] != data:
                    duplicate_conflict = True
                continue

            rows = []
            for condition, metrics in data["conditions"].items():
                paired = metrics.get("paired_vs_full_image") or {}
                for method, val in metrics["methods"].items():
                    test = paired.get(method) or {}
                    rows.append({
                        "condition": condition,
                        "method": method,
                        "accuracy": val["accuracy"],
                        "macro_f1": val["macro_f1"],
                        "latency_ms": val["mean_latency_ms"],
                        # Exact paired McNemar test against the full-image CNN
                        # (None for the CNN itself or older artifacts).
                        "mcnemar_p": test.get("mcnemar_p"),
                    })
            reports[seed] = data
        except (OSError, ValueError, KeyError, TypeError):
            continue

    provenance_consistent = not provenance_errors and not duplicate_conflict
    if provenance_consistent:
        runs = []
        for seed in sorted(reports):
            data = reports[seed]
            rows = []
            for condition, metrics in data["conditions"].items():
                paired = metrics.get("paired_vs_full_image") or {}
                for method, val in metrics["methods"].items():
                    test = paired.get(method) or {}
                    rows.append({
                        "condition": condition,
                        "method": method,
                        "accuracy": val["accuracy"],
                        "macro_f1": val["macro_f1"],
                        "latency_ms": val["mean_latency_ms"],
                        # Exact paired McNemar test against the full-image CNN
                        # (None for the CNN itself or older artifacts).
                        "mcnemar_p": test.get("mcnemar_p"),
                    })
            runs.append({"seed": f"seed_{seed}", "rows": rows})
        available_seeds = sorted(reports)
    else:
        # Fail closed: never average reports from different CNNs/manifests or
        # ambiguous duplicate seed artifacts.
        runs = []
        available_seeds = []

    missing_seeds = [seed for seed in expected_seeds if seed not in available_seeds]
    return {
        "runs": runs,
        "source": "offline R4 artifacts",
        "expected_seeds": expected_seeds,
        "available_seeds": available_seeds,
        "missing_seeds": missing_seeds,
        "complete": provenance_consistent and not missing_seeds,
        "provenance_consistent": provenance_consistent,
        "provenance_errors": provenance_errors,
        "duplicate_seed_conflict": duplicate_conflict,
    }

# Demo gallery: original scene assets ship with the frontend's Vite public directory.
# Optional official Intel test files are exposed only if INTEL_ROOT is explicitly supplied;
# raw Kaggle images are never committed. Gallery samples are not scientific accuracy results.
GALLERY_LABELS = {
    "buildings": "Architecture urbaine", "forest": "Forêt", "glacier": "Glacier",
    "mountain": "Montagne", "sea": "Littoral", "street": "Rue urbaine",
}
GALLERY_SCENARIOS = {
    "original": ("Original", "Aucune transformation.", "clean", None),
    "blur": ("Flou gaussien", "Rayon : 3 px.", "blur", 3.0),
    "bright": ("Surexposition", "Luminosité multipliée par 1,8.", "brightness", 1.8),
    "noise": ("Bruit gaussien", "Écart-type : 35 sur 255.", "noise", 35.0),
    "contrast": ("Contraste réduit", "Facteur de contraste : 0,45 (démo uniquement).", None, None),
    "dark": ("Sous-exposition", "Luminosité multipliée par 0,4.", "brightness", 0.4),
    "occlusion": ("Occultation", "Rectangle couvrant environ 30 % de la scène.", "occlusion", .30),
    "jpeg": ("Compression JPEG", "Qualité de recompression : 8/100.", "jpeg", 8.0),
}


def gallery_items():
    local = ROOT / "webapp/frontend/dist/gallery"
    if not local.is_dir():
        local = ROOT / "webapp/frontend/public/gallery"
    items = {}
    for key, label in GALLERY_LABELS.items():
        path = local / f"{key}.jpg"
        if path.is_file():
            items[key] = (path, label, "Scène de démonstration originale (image synthétique)", None)
    if os.getenv("INTEL_ROOT"):
        root = Path(os.environ["INTEL_ROOT"])
        test = root / "seg_test" / "seg_test"
        if not test.is_dir():
            test = root / "seg_test"
        for key, label in GALLERY_LABELS.items():
            samples = sorted((test / key).glob("*.jpg"))
            if samples:
                items[f"intel-{key}"] = (samples[0], f"{label} · Intel", "Intel Image Classification — test officiel, démonstration uniquement", key)
    return items


@app.get("/api/gallery")
def gallery():
    return {"images": [
        {"id": key, "label": label, "url": f"/api/gallery/{key}", "source": source,
         "description": source, "expected": expected}
        for key, (_, label, source, expected) in gallery_items().items()
    ], "scenarios": [
        {"id": key, "label": label, "description": description}
        for key, (label, description, _, _) in GALLERY_SCENARIOS.items()
    ]}


@app.get("/api/gallery/{image_id}")
def gallery_image(image_id: str, scenario: str = "original"):
    """Return exact transformed pixels consumed by both live CNN and REINFORCE."""
    items = gallery_items()
    if image_id not in items:
        raise HTTPException(404, "Image de galerie inconnue")
    if scenario not in GALLERY_SCENARIOS:
        raise HTTPException(422, "Scénario inconnu")
    path = items[image_id][0]
    try:
        # Keep original coordinates, avoid interpolation or an extra lossy encoding.
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if scenario == "contrast":
            image = ImageEnhance.Contrast(image).enhance(.45)
        else:
            _, _, kind, severity = GALLERY_SCENARIOS[scenario]
            if kind != "clean":
                # Deterministic substreams shared with the scientific perturbation code.
                image = Image.fromarray(apply_perturbation(image, kind, severity, seed=42, index=list(items).index(image_id)))
        output = io.BytesIO()
        image.save(output, format="PNG")
    except (OSError, ValueError):
        raise HTTPException(503, "Image de galerie indisponible")
    return Response(output.getvalue(), media_type="image/png",
                    headers={"Cache-Control": "public, max-age=3600"})


dist = ROOT / "webapp/frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
