"""R1/R2/R3: train on Intel train, select on validation only, never on test."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.agents.reinforce import ReinforceAgent, act_in_env

CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")


def read_manifest(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    splits = {key: [] for key in ("train", "validation", "test")}
    paths = set()
    for row in rows:
        split, label, file = row["split"], row["label"], row["filepath"]
        if split not in splits or label not in CLASSES or not file:
            raise ValueError(f"Invalid manifest row: {row}")
        file_key = Path(file).as_posix()
        if Path(file).is_absolute() or ".." in Path(file).parts or file_key in paths:
            raise ValueError(f"Duplicate or invalid image path: {file}")
        paths.add(file_key)
        splits[split].append(row)
    for name in splits:
        if {r["label"] for r in splits[name]} != set(CLASSES):
            raise ValueError(f"Missing classes in {name}")
    return splits


def validation_indices(rows, limit, seed):
    """Fixed class-stratified sample, identical for every candidate."""
    if limit == 0 or limit >= len(rows):
        return list(range(len(rows)))
    if limit < len(CLASSES):
        raise ValueError("Validation limit must cover all six classes")
    rng = random.Random(seed)
    buckets = {c: [i for i, r in enumerate(rows) if r["label"] == c] for c in CLASSES}
    for bucket in buckets.values():
        rng.shuffle(bucket)
    # Allocate proportionally by largest remainder, retaining at least one per class.
    quota = {c: min(len(buckets[c]), max(1, int(limit * len(buckets[c]) / len(rows)))) for c in CLASSES}
    while sum(quota.values()) > limit:
        c = max((c for c in CLASSES if quota[c] > 1),
                key=lambda c: quota[c] - limit * len(buckets[c]) / len(rows))
        quota[c] -= 1
    while sum(quota.values()) < limit:
        c = max((c for c in CLASSES if quota[c] < len(buckets[c])),
                key=lambda c: limit * len(buckets[c]) / len(rows) - quota[c])
        quota[c] += 1
    return sorted(i for c in CLASSES for i in buckets[c][:quota[c]])


def score_candidate(env, agent, rows, indices, seed, max_steps):
    """Labels stay outside env and policy; use them only after the trajectory."""
    if env.reward_mode != "confidence" or env.labels is not None:
        raise ValueError("Validation environment must be label-free")
    truth, predictions, lengths, stopped = [], [], [], []
    first_stops, changed_rois, first_actions, final_windows = [], [], [], []
    action_names = tuple(getattr(env, "ACTION_NAMES", ("up", "down", "left", "right", "shrink", "stop")))
    for index in indices:
        obs, info = env.reset(seed=seed + index, options={"image_index": index})
        initial = info.get("window_xyxy")
        first_action = None
        terminated = truncated = False
        for steps in range(1, max_steps + 1):
            action = act_in_env(agent, obs, env, deterministic=True)
            if first_action is None:
                first_action = action
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        if not (terminated or truncated):
            raise RuntimeError("Environment violated max_steps")
        probs = np.asarray(info["classifier_probabilities"], dtype=float)
        if probs.shape != (6,) or not np.isfinite(probs).all():
            raise ValueError("Invalid six-class classifier output")
        predictions.append(int(probs.argmax()))
        truth.append(CLASSES.index(rows[index]["label"]))
        lengths.append(steps)
        stopped.append(info.get("stop_reason", "agent_stop" if terminated else "max_steps") == "agent_stop")
        first_stops.append(first_action == 5)
        first_actions.append(int(first_action))
        final_windows.append(tuple(info["window_xyxy"]))
        if initial is not None:
            changed_rois.append(tuple(info["window_xyxy"]) != tuple(initial))
    first_action_histogram = {
        action_names[action]: first_actions.count(action) for action in range(len(action_names))
    }
    unique_final_roi_count = len(set(final_windows))
    return {"accuracy": float(accuracy_score(truth, predictions)),
            "macro_f1": float(f1_score(truth, predictions, labels=list(range(6)),
                                       average="macro", zero_division=0)),
            "mean_steps": float(np.mean(lengths)),
            "stop_episode_fraction": float(np.mean(stopped)),
            "first_stop_fraction": float(np.mean(first_stops)),
            "directional_first_action_fraction": float(np.mean([action in (0, 1, 2, 3) for action in first_actions])),
            "first_action_histogram": first_action_histogram,
            "unique_final_roi_count": unique_final_roi_count,
            "unique_final_roi_fraction": unique_final_roi_count / len(final_windows),
            "changed_final_roi_fraction": float(np.mean(changed_rois)) if changed_rois else None,
            "images": len(indices)}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def create_intel_env(*, checkpoint_path, classifier_device, **kwargs):
    """Factory wrapper keeping the CNN device consistent with the policy."""
    from src.models.classifier import SceneClassifier
    from src.environment.factory import create_env_from_manifest
    model = SceneClassifier(checkpoint_path, device=classifier_device)
    return create_env_from_manifest(checkpoint_path=checkpoint_path, classifier=model, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--eval-every-updates", type=int, default=25)
    parser.add_argument("--validation-sample-seed", type=int, default=42)
    parser.add_argument("--validation-limit", type=int, default=300,
                        help="Fixed stratified candidate selection subset; 0 means all validation.")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--initial-window-ratio", type=float, default=None,
                        help="Initial ROI ratio in (0, 1]; defaults to 1.0 for V2 and 0.75 for V1.")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--train-reward-mode", choices=("label", "confidence"), default="label",
                        help="Reward utilisée sur train ; confidence est une ablation sans labels.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--exploration-v2", action="store_true")
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    args = parser.parse_args()
    if min(args.episodes, args.batch_size, args.eval_episodes,
           args.eval_every_updates, args.max_steps) < 1 or args.validation_limit < 0:
        parser.error("Invalid experiment budget")
    if args.learning_rate <= 0 or not 0.0 <= args.gamma <= 1.0:
        parser.error("learning-rate must be > 0 and gamma must be in [0, 1]")
    if args.initial_window_ratio is not None and not 0.25 <= args.initial_window_ratio <= 1.0:
        parser.error("initial-window-ratio must be between 0.25 and 1.0")
    initial_window_ratio = args.initial_window_ratio
    if initial_window_ratio is None:
        initial_window_ratio = 1.0 if args.exploration_v2 else 0.75
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    # These imports must resolve to the integrated R2/R3 modules, not a mock.
    from src.models.classifier import SceneClassifier
    from src.environment.factory import create_env_from_manifest
    splits = read_manifest(args.manifest)
    if not args.classifier.is_file():
        raise FileNotFoundError(args.classifier)
    if args.exploration_v2:
        checkpoint = torch.load(args.classifier, map_location="cpu", weights_only=True)
        if checkpoint.get("manifest_sha256") != sha256(args.manifest):
            raise ValueError("V2 requires a checkpoint bound to the exact manifest")
        if checkpoint.get("training_augmentation") != "region_aware_random_resized_crop":
            raise ValueError("V2 requires the crop-augmented CNN")
        del checkpoint
    classifier = SceneClassifier(args.classifier, device=args.device)
    if tuple(classifier.class_names) != CLASSES:
        raise ValueError("CNN checkpoint class mapping mismatch")
    common = dict(data_root=str(args.data_root.resolve()),
                  manifest_path=str(args.manifest.resolve()),
                  checkpoint_path=str(args.classifier.resolve()),
                  max_steps=args.max_steps,
                  initial_window_ratio=initial_window_ratio)
    if args.exploration_v2:
        common.update(relative_reward=True, enforce_action_mask=True)
    train = create_env_from_manifest(**common, split="train", classifier=classifier,
                                      reward_mode=args.train_reward_mode)
    validation = create_env_from_manifest(**common, split="validation", classifier=classifier)
    try:
        for env in (train, validation):
            obs, info = env.reset(seed=args.seed, options={"image_index": 0})
            if obs.shape != (224, 224, 3) or obs.dtype != np.uint8 or env.action_space.n != 6:
                raise ValueError("Gymnasium observation/action contract mismatch")
            if any(k in info for k in ("label", "true_label", "target")):
                raise ValueError("Label leaked in environment info")
            if args.exploration_v2:
                assert not env.action_mask()[5] and env.action_mask()[4]
                _, _, terminated, truncated, _ = env.step(4)
                if terminated or truncated:
                    continue
            _, _, terminated, truncated, _ = env.step(5)
            if not terminated or truncated:
                raise ValueError("STOP semantics mismatch")
        if (train.reward_mode != args.train_reward_mode
                or validation.reward_mode != "confidence"
                or validation.labels is not None
                or (train.reward_mode == "label" and train.labels is None)
                or (train.reward_mode == "confidence" and train.labels is not None)):
            raise ValueError("Training/validation reward isolation violated")
        print("R1/R2/R3 preflight OK:", {k: len(v) for k,v in splits.items()},
              "device:", args.device, flush=True)
        if args.preflight:
            return
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise ValueError("Output directory is not empty; use a new run directory.")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        indices = validation_indices(splits["validation"], args.validation_limit, args.validation_sample_seed)
        # Release preflight model before the training subprocess.
    finally:
        train.close()
        validation.close()
    del train, validation, classifier
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    # Existing R1 runner uses actual R3 factory; validation reward never selects a model.
    factory = "scripts.run_reinforce_intel:create_intel_env"
    cmd = [sys.executable, str(ROOT / "scripts/train_reinforce.py"),
           "--train-env-factory", factory, "--eval-env-factory", factory,
           "--train-env-kwargs", json.dumps(dict(common, split="train", classifier_device=args.device,
                                                   reward_mode=args.train_reward_mode)),
           "--eval-env-kwargs", json.dumps(dict(common, split="validation", classifier_device=args.device)),
           "--episodes", str(args.episodes), "--batch-size", str(args.batch_size),
           "--learning-rate", str(args.learning_rate), "--gamma", str(args.gamma),
           "--eval-episodes", str(args.eval_episodes),
           "--eval-every-updates", str(args.eval_every_updates),
           "--seed", str(args.seed), "--device", args.device,
           "--output-dir", str(args.output_dir.resolve())]
    if args.exploration_v2:
        cmd += ["--mask-invalid-actions", "--entropy-coef", str(args.entropy_coef)]
    started = time.monotonic()
    subprocess.run(cmd, check=True, cwd=ROOT)
    train_seconds = time.monotonic() - started
    # Compare deterministic policies on the same validation images only.
    classifier = SceneClassifier(args.classifier, device=args.device)
    validation = create_env_from_manifest(**common, split="validation", classifier=classifier)
    candidates = sorted(args.output_dir.glob("reinforce_checkpoint_episode_*.pt"))
    if not candidates:
        raise RuntimeError("No validation checkpoint candidates were produced")
    scores = []
    try:
        for path in candidates:
            agent = ReinforceAgent.load(path, device=args.device)
            score = score_candidate(validation, agent, splits["validation"],
                                    indices, args.seed, args.max_steps)
            scores.append({"checkpoint": path.name, **score})
            print(scores[-1], flush=True)
            del agent
        # Rank by the fixed validation sample, then enforce the full-validation
        # eligibility gate before selecting any checkpoint. Never inspect test.
        ranked = sorted(scores, key=lambda x: (x["macro_f1"], x["accuracy"], -x["mean_steps"]), reverse=True)
        full_checks = []
        best = full = None
        for candidate in ranked:
            agent = ReinforceAgent.load(args.output_dir / candidate["checkpoint"], device=args.device)
            metrics = score_candidate(validation, agent, splits["validation"],
                                      list(range(len(splits["validation"]))), args.seed, args.max_steps)
            del agent
            eligible = not args.exploration_v2 or (
                metrics["directional_first_action_fraction"] >= 0.05 and metrics["unique_final_roi_count"] >= 3)
            full_checks.append({"checkpoint": candidate["checkpoint"], "eligible": eligible, "metrics": metrics})
            print("Full validation eligibility:", candidate["checkpoint"], eligible, flush=True)
            if eligible:
                best, full = candidate, metrics
                break
        if best is None:
            (args.output_dir / "validation_eligibility.json").write_text(json.dumps(full_checks, indent=2), encoding="utf-8")
            raise RuntimeError("No validation-ranked checkpoint passes the V2 full-validation diversity gate.")
        import shutil
        shutil.copyfile(args.output_dir / best["checkpoint"], args.output_dir / "best_reinforce_checkpoint.pt")
    finally:
        validation.close()
    try:
        commit = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    report = {"seed": args.seed, "commit": commit, "device": args.device,
              "learning_rate": args.learning_rate, "gamma": args.gamma,
              "train_reward_mode": args.train_reward_mode,
              "exploration_v2": args.exploration_v2, "environment_kwargs": {k:v for k,v in common.items() if k not in ("data_root","manifest_path","checkpoint_path")},
              "entropy_coef": args.entropy_coef if args.exploration_v2 else 0.0,
              "episodes": args.episodes, "classifier_calls_at_reset": 2,
              "gpu": torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else None,
              "torch_version": str(torch.__version__), "training_seconds": train_seconds,
              "classifier_sha256": sha256(args.classifier), "manifest_sha256": sha256(args.manifest),
              "selected_policy_sha256": sha256(args.output_dir / "best_reinforce_checkpoint.pt"),
              "split_counts": {k:len(v) for k,v in splits.items()},
              "selection_metric": "validation macro F1 among full-validation eligible checkpoints", "selection_indices": indices,
              "full_validation_eligibility_checks": full_checks,
              "validation_sample_seed": args.validation_sample_seed,
              "candidates": scores, "selected": best, "full_validation": full,
              "test_used_for_selection": False}
    (args.output_dir / "validation_selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Selected:", best, "Full validation:", full, flush=True)


if __name__ == "__main__":
    main()
