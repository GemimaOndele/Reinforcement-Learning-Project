"""SceneFocus inference service. No random weights or fabricated predictions."""
from __future__ import annotations
import hashlib
import io
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFilter, ImageEnhance

CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 20_000_000

def decode_image(raw):
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Image vide ou supérieure à 15 Mo.")
    with Image.open(io.BytesIO(raw)) as im:
        if im.format not in {"JPEG", "PNG", "WEBP"}:
            raise ValueError("Format non autorisé (JPEG, PNG, WebP).")
        if im.width * im.height > MAX_PIXELS:
            raise ValueError("Image supérieure à 20 mégapixels.")
        return ImageOps.exif_transpose(im).convert("RGB")

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def validate_probabilities(values):
    if set(values) != set(CLASSES):
        raise ValueError("Classes du CNN incompatibles.")
    probs = np.asarray([values[c] for c in CLASSES], dtype=float)
    if not np.all(np.isfinite(probs)) or np.any(probs < 0) or not np.isclose(probs.sum(), 1, atol=1e-4):
        raise ValueError("Probabilités invalides.")
    return {c: float(p) for c, p in zip(CLASSES, probs)}

def top1(probs):
    label = max(probs, key=probs.get)
    return {"label": label, "confidence": probs[label], "probabilities": probs}

def flag_result(result, threshold, expected=None):
    if not 0 <= threshold <= 1 or expected not in (None, *CLASSES):
        raise ValueError("Seuil ou classe attendue invalide.")
    reasons = []
    baseline, focused = result["baseline"], result.get("focused")
    for title, pred in (("CNN", baseline), ("REINFORCE", focused)):
        if pred is not None and pred["confidence"] < threshold:
            reasons.append(f"Confiance {title} faible")
    if focused and baseline["label"] != focused["label"]:
        reasons.append("Désaccord CNN / REINFORCE")
    if expected and (focused or baseline)["label"] != expected:
        reasons.append("Scène différente de celle attendue")
    return reasons

class InferenceService:
    def __init__(self, classifier, agent=None, env_factory=None, provenance=None):
        self.classifier, self.agent, self.env_factory = classifier, agent, env_factory
        self.provenance = provenance or {}
        if tuple(classifier.class_names) != CLASSES:
            raise ValueError("Ordre des classes incompatible.")
        if agent is not None and env_factory is None:
            raise ValueError("Environnement requis avec la politique.")

    @classmethod
    def from_paths(cls, cnn_path, policy_path=None):
        from src.models.classifier import SceneClassifier
        cnn = Path(cnn_path)
        if not cnn.is_file():
            raise FileNotFoundError("Checkpoint CNN absent.")
        model = SceneClassifier(str(cnn), device="cpu")
        provenance = {"cnn_sha256": sha256_file(cnn)}
        if policy_path is None:
            return cls(model, provenance=provenance)
        from src.agents.reinforce import ReinforceAgent
        from src.environment.region_selection import RegionSelectionEnv
        policy = Path(policy_path)
        if not policy.is_file():
            raise FileNotFoundError("Checkpoint REINFORCE absent.")
        agent = ReinforceAgent.load(policy, device="cpu")
        if agent.config.num_actions != 6:
            raise ValueError("Politique incompatible : six actions attendues.")
        agent.policy.eval()
        provenance["policy_sha256"] = sha256_file(policy)
        return cls(model, agent, RegionSelectionEnv, provenance)

    def analyze(self, image, *, max_steps=10, seed=42):
        if not 1 <= max_steps <= 10:
            raise ValueError("Budget attendu : 1 à 10 actions.")
        image = image.convert("RGB")
        started = time.perf_counter()
        baseline = top1(validate_probabilities(self.classifier.predict(image)))
        baseline_ms = (time.perf_counter() - started) * 1000
        result = {"baseline": baseline, "baseline_ms": baseline_ms,
                  "focused": None, "trajectory": [], "steps": 0,
                  "stop_reason": None, "seed": seed, "provenance": self.provenance}
        if self.agent is None:
            return result
        started = time.perf_counter()
        from src.agents.reinforce import act_in_env
        options = {}
        if getattr(getattr(self.agent, "config", None), "mask_invalid_actions", False):
            options = dict(initial_window_ratio=1.0, relative_reward=True, enforce_action_mask=True)
        env = self.env_factory(images=[np.asarray(image)], classifier=self.classifier,
                               reward_mode="confidence", max_steps=max_steps, **options)
        try:
            obs, info = env.reset(seed=seed, options={"image_index": 0})
            terminated = truncated = False
            for i in range(max_steps):
                action = act_in_env(self.agent, obs, env, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            if not (terminated or truncated):
                raise RuntimeError("Budget Gymnasium non respecté.")
            probs = validate_probabilities(dict(zip(CLASSES, map(float, info["classifier_probabilities"]))))
            result.update(focused=top1(probs), steps=i+1,
                          final_window=list(map(int, info["window_xyxy"])),
                          stop_reason=info.get("stop_reason") or ("agent_stop" if terminated else "max_steps"),
                          trajectory=[{"step": int(t["step"]), "action": str(t["action"]),
                                       "window_xyxy": list(map(int, t["window_xyxy"])),
                                       "score": float(t["score"]) if "score" in t else None}
                                      for t in info["trajectory"]],
                          focused_ms=(time.perf_counter()-started)*1000)
        finally:
            env.close()
        return result

def annotate(image, window, color="#17d7a0"):
    copy = image.copy()
    draw = ImageDraw.Draw(copy)
    x0,y0,x1,y1 = window
    draw.rectangle((x0,y0,x1-1,y1-1), outline=color, width=max(2, min(image.size)//100))
    return copy

def perturb(image, kind, severity):
    if not 1 <= severity <= 5:
        raise ValueError("Niveau attendu : 1 à 5.")
    if kind == "Flou":
        return image.filter(ImageFilter.GaussianBlur(radius=severity))
    if kind == "Luminosité réduite":
        return ImageEnhance.Brightness(image).enhance(1 - severity * .13)
    if kind == "Bruit":
        rng = np.random.default_rng(42)
        arr = np.asarray(image).astype(float)
        return Image.fromarray(np.clip(arr + rng.normal(0, severity*8, arr.shape), 0, 255).astype(np.uint8))
    if kind == "Occultation":
        out = image.copy()
        w,h = out.size
        side = max(1, round(min(w,h)*severity/10))
        x,y = (w-side)//2,(h-side)//2
        ImageDraw.Draw(out).rectangle((x,y,x+side-1,y+side-1), fill=(0,0,0))
        return out
    raise ValueError("Perturbation inconnue.")
