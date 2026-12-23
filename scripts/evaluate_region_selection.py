"""Compare full-image, center/random crops and REINFORCE on Intel.

Ground-truth labels are read only by this offline evaluator after prediction.
They are never passed to RegionSelectionEnv or to the policy at evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image


def crop_box(width: int, height: int, ratio: float, *, mode: str, seed: int) -> tuple[int, int, int, int]:
    """Return a reproducible crop with the same relative size as the env window."""
    if width < 1 or height < 1 or not 0 < ratio <= 1:
        raise ValueError("positive image dimensions and ratio in (0, 1] are required")
    crop_w, crop_h = max(1, round(width * ratio)), max(1, round(height * ratio))
    if mode == "center":
        x0, y0 = (width - crop_w) // 2, (height - crop_h) // 2
    elif mode == "random":
        rng = random.Random(seed)
        x0 = rng.randint(0, width - crop_w)
        y0 = rng.randint(0, height - crop_h)
    else:
        raise ValueError("mode must be center or random")
    return x0, y0, x0 + crop_w, y0 + crop_h


def crop_rgb(image: Image.Image, box: tuple[int, int, int, int], size: int = 224) -> np.ndarray:
    """Apply the exact RGB crop/resize convention used by the environment."""
    if size < 1:
        raise ValueError("size must be positive")
    return np.asarray(
        image.crop(box).resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    ).copy()


def metric_summary(truth: list[int], predictions: list[int], classes: list[str]) -> dict:
    if not truth or len(truth) != len(predictions):
        raise ValueError("truth and predictions must have the same non-zero length")
    count = len(classes)
    matrix = np.zeros((count, count), dtype=np.int64)
    for expected, predicted in zip(truth, predictions):
        if not 0 <= expected < count or not 0 <= predicted < count:
            raise ValueError("class index is outside the declared class list")
        matrix[expected, predicted] += 1
    precision_values, recall_values, f1_values = [], [], []
    for index in range(count):
        true_positive = int(matrix[index, index])
        predicted_positive = int(matrix[:, index].sum())
        actual_positive = int(matrix[index, :].sum())
        precision = true_positive / predicted_positive if predicted_positive else 0.0
        recall = true_positive / actual_positive if actual_positive else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
    return {
        "images": len(truth),
        "accuracy": float(np.trace(matrix) / len(truth)),
        "macro_precision": float(np.mean(precision_values)),
        "macro_recall": float(np.mean(recall_values)),
        "macro_f1": float(np.mean(f1_values)),
        "confusion_matrix": matrix.tolist(),
        "class_names": classes,
    }

def aggregate_seed_reports(reports: list[dict]) -> dict:
    if not reports:
        raise ValueError("at least one seed report is required")
    result = {"seeds": [int(item["seed"]) for item in reports], "runs": len(reports), "methods": {}}
    metric_names = (
        "accuracy", "macro_precision", "macro_recall", "macro_f1",
        "mean_classifier_calls", "mean_steps", "mean_latency_seconds",
    )
    for method in reports[0]["methods"]:
        result["methods"][method] = {}
        for metric in metric_names:
            values = [float(item["methods"][method][metric]) for item in reports]
            result["methods"][method][metric] = {
                "mean": statistics.fmean(values),
                "std": statistics.pstdev(values),
                "values": values,
            }
    return result


def file_sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_seed(args, seed: int) -> dict:
    from src.environment import create_env_from_manifest
    from src.models.classifier import SceneClassifier
    from src.agents.reinforce import ReinforceAgent, act_in_env

    with args.manifest.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("split") == args.split]
    if not rows:
        raise ValueError(f"manifest contains no rows for split={args.split!r}")
    classes = sorted({row["label"] for row in rows})
    if len(classes) != 6:
        raise ValueError(f"expected six classes, got {classes}")
    classifier = SceneClassifier(args.classifier, device=args.device)
    if list(classifier.class_names) != classes:
        raise ValueError(
            f"classifier class order {classifier.class_names} differs from manifest {classes}"
        )
    policy_path = (
        args.policy_dir / f"seed_{seed}" / "best_reinforce_checkpoint.pt"
        if args.policy_dir is not None else args.policy
    )
    if not policy_path.is_file():
        raise FileNotFoundError(policy_path)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    policy = ReinforceAgent.load(policy_path, device=args.device)
    env = create_env_from_manifest(
        data_root=args.data_root, manifest_path=args.manifest,
        checkpoint_path=args.classifier, classifier=classifier, split=args.split,
        max_steps=args.max_steps, initial_window_ratio=1.0 if policy.config.mask_invalid_actions else args.window_ratio,
        relative_reward=policy.config.mask_invalid_actions, enforce_action_mask=policy.config.mask_invalid_actions,
        no_improvement_patience=args.no_improvement_patience,
        no_improvement_mode=args.no_improvement_mode,
    )
    if env.reward_mode != "confidence" or env.labels is not None:
        raise RuntimeError("evaluation environment must be label-free")

    method_names = ("full_image", "center_crop", "random_crop", "reinforce")
    predictions = {name: [] for name in method_names}
    calls = {name: 0 for name in method_names}
    steps = {name: [] for name in method_names}
    rewards, latencies = [], {name: [] for name in method_names}
    evidence = []
    try:
        for index, row in enumerate(rows):
            image_path = (args.data_root / row["filepath"]).resolve()
            if not image_path.is_relative_to(args.data_root.resolve()) or not image_path.is_file():
                raise ValueError(f"invalid or missing image path: {row['filepath']}")
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            truth = classes.index(row["label"])

            started = time.perf_counter()
            full_probs = classifier.predict(image)
            latencies["full_image"].append(time.perf_counter() - started)
            predictions["full_image"].append(int(np.argmax([full_probs[name] for name in classes])))
            calls["full_image"] += 1
            steps["full_image"].append(0)

            for method in ("center_crop", "random_crop"):
                box = crop_box(
                    image.width, image.height, args.window_ratio,
                    mode="center" if method == "center_crop" else "random",
                    seed=seed * 1_000_003 + index,
                )
                crop = crop_rgb(image, box)
                started = time.perf_counter()
                probs = classifier.predict(crop)
                latencies[method].append(time.perf_counter() - started)
                predictions[method].append(int(np.argmax([probs[name] for name in classes])))
                calls[method] += 1
                steps[method].append(0)

            started = time.perf_counter()
            observation, info = env.reset(seed=seed + index, options={"image_index": index})
            total_reward, episode_steps = 0.0, 0
            terminated = truncated = False
            while not (terminated or truncated):
                action = act_in_env(policy, observation, env, deterministic=not args.stochastic_policy)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                episode_steps += 1
            elapsed = time.perf_counter() - started
            final_probs = np.asarray(info["classifier_probabilities"], dtype=np.float64)
            if final_probs.shape != (6,) or not np.isfinite(final_probs).all():
                raise RuntimeError("invalid final class probabilities")
            selected_box = tuple(int(v) for v in info["best_window_xyxy"])
            selected_crop = crop_rgb(image, selected_box)
            selected_probs_dict = classifier.predict(selected_crop)
            selected_probs = np.asarray([selected_probs_dict[name] for name in classes])
            if not np.allclose(final_probs, selected_probs, rtol=1e-5, atol=1e-6):
                raise RuntimeError(f"selected window/probabilities mismatch on image index {index}")
            predictions["reinforce"].append(int(final_probs.argmax()))
            calls["reinforce"] += int(info["step"]) + 2
            steps["reinforce"].append(episode_steps)
            rewards.append(total_reward)
            latencies["reinforce"].append(elapsed)
            evidence.append({
                "image_index": index, "filepath": row["filepath"], "true_label": row["label"],
                "prediction": classes[int(final_probs.argmax())],
                "best_window_xyxy": list(selected_box), "best_score": float(info["best_score"]),
                "steps": episode_steps, "classifier_calls": int(info["step"]) + 2,
                "stop_reason": info["stop_reason"], "episode_reward": total_reward,
                "probabilities": final_probs.tolist(), "trajectory": info["trajectory"],
                "selected_window_recomputed": True,
                "audit_extra_classifier_call": 1,
            })
    finally:
        env.close()

    truth_indices = [classes.index(row["label"]) for row in rows]
    methods = {}
    for method in method_names:
        methods[method] = {
            **metric_summary(truth_indices, predictions[method], classes),
            "mean_classifier_calls": float(calls[method] / len(rows)),
            "mean_steps": float(np.mean(steps[method])),
            "mean_latency_seconds": float(np.mean(latencies[method])),
        }
        if method == "reinforce":
            methods[method]["mean_episode_reward"] = float(np.mean(rewards))
            methods[method]["audit_extra_classifier_calls"] = len(rows)
    return {
        "seed": seed, "split": args.split, "images": len(rows),
        "classifier_sha256": file_sha256(args.classifier),
        "manifest_sha256": file_sha256(args.manifest),
        "policy_path": str(policy_path),
        "policy_sha256": file_sha256(policy_path),
        "methods": methods, "episodes": evidence,
        "policy_mode": "stochastic" if args.stochastic_policy else "deterministic",
        "test_used_for_selection": False,
    }


def main() -> None:
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    policy_group = parser.add_mutually_exclusive_group(required=True)
    policy_group.add_argument("--policy", type=Path)
    policy_group.add_argument(
        "--policy-dir", type=Path,
        help="Directory produced by run_reinforce_seeds.py; expects seed_<N>/best_reinforce_checkpoint.pt.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--window-ratio", type=float, default=0.8)
    parser.add_argument("--no-improvement-patience", type=int)
    parser.add_argument("--no-improvement-mode", choices=("consecutive", "since_best"), default="since_best")
    parser.add_argument("--stochastic-policy", action="store_true")
    args = parser.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error("--seeds must contain unique integer seeds")
    if args.max_steps < 1 or not 0 < args.window_ratio <= 1:
        parser.error("max-steps must be positive and window-ratio in (0, 1]")
    if args.no_improvement_patience is not None and args.no_improvement_patience < 1:
        parser.error("no-improvement-patience must be positive")
    for path in (args.manifest, args.classifier):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.policy is not None and not args.policy.is_file():
        raise FileNotFoundError(args.policy)
    if args.policy_dir is not None and not args.policy_dir.is_dir():
        raise FileNotFoundError(args.policy_dir)
    if not args.data_root.is_dir():
        raise FileNotFoundError(args.data_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for seed in seeds:
        report = evaluate_seed(args, seed)
        reports.append(report)
        (args.output_dir / f"evaluation_seed_{seed}.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(json.dumps({
            "seed": seed,
            "metrics": {name: {key: value for key, value in data.items()
                               if key in ("accuracy", "macro_f1", "mean_steps",
                                          "mean_classifier_calls", "mean_latency_seconds")}
                        for name, data in report["methods"].items()},
        }, indent=2), flush=True)
    summary = aggregate_seed_reports(reports)
    summary.update({
        "split": args.split, "classifier_sha256": reports[0]["classifier_sha256"],
        "manifest_sha256": reports[0]["manifest_sha256"],
        "policy_sha256_by_seed": {str(item["seed"]): item["policy_sha256"] for item in reports},
        "test_used_for_selection": False,
    })
    (args.output_dir / "seed_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
