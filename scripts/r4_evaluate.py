"""R4 — Évaluation CNN seul / CNN + REINFORCE, propre et sous perturbations.

Exemple (depuis la racine, avec les modules R1/R2/R3 intégrés) :

    python -m scripts.r4_evaluate --data-root "$INTEL_ROOT" \
        --manifest results/data_manifest.csv --classifier models/resnet18_best.pt \
        --policy models/best_reinforce_checkpoint.pt --output-dir results/r4 \
        --split test --grid

Règles : sélection des checkpoints faite en amont sur validation ; ce script ne
règle rien sur le test. Les labels ne sont lus qu'après prédiction pour les
métriques (et pour la borne oracle, signalée comme non déployable).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.perturbations import DEFAULT_SEVERITIES, PerturbedImages, condition_grid  # noqa: E402
from src.evaluation.runner import evaluate_images, summarize  # noqa: E402
from src.evaluation import plots  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(manifest: Path, split: str, max_per_class: int | None, seed: int) -> list[dict]:
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("split") == split]
    if not rows:
        raise SystemExit(f"no rows for split={split!r} in {manifest}")
    if max_per_class:
        rng = random.Random(seed)
        by_class: dict[str, list[dict]] = {}
        for row in rows:
            by_class.setdefault(row["label"], []).append(row)
        rows = []
        for label in sorted(by_class):
            group = sorted(by_class[label], key=lambda r: r["filepath"])
            rng.shuffle(group)
            rows.extend(sorted(group[:max_per_class], key=lambda r: r["filepath"]))
    return rows


def hardware_info() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "processor": platform.processor() or platform.machine(), "cpu_count": os.cpu_count()}
    try:
        import torch
        info.update(torch=torch.__version__, torch_threads=torch.get_num_threads(),
                    cuda=torch.cuda.is_available(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception as exc:  # pragma: no cover - informatif seulement
        info["torch_error"] = repr(exc)
    return info


def write_table(rows: list[dict], output: Path) -> None:
    fields = ["condition", "perturbation", "severity", "method", "images", "accuracy", "acc_ci_low", "acc_ci_high",
              "macro_precision", "macro_recall", "macro_f1", "mean_latency_ms", "mean_classifier_calls",
              "mean_steps", "delta_vs_full", "delta_ci_low", "delta_ci_high", "mcnemar_p",
              "only_full_correct", "only_method_correct"]
    with (output / "robustness_table.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| Condition | Méthode | Accuracy | IC 95 % | F1 macro | Δ vs CNN (IC 95 %) | McNemar p | Appels CNN | Latence (ms) |",
             "|---|---|---:|---|---:|---|---:|---:|---:|"]
    for r in rows:
        delta = "—" if r.get("delta_vs_full") in (None, "") else (
            f"{r['delta_vs_full'] * 100:+.2f} [{r['delta_ci_low'] * 100:+.2f} ; {r['delta_ci_high'] * 100:+.2f}]")
        pval = "—" if r.get("mcnemar_p") in (None, "") else f"{r['mcnemar_p']:.3g}"
        lines.append(
            f"| {r['condition']} | {plots.LABELS_FR.get(r['method'], r['method'])} | {r['accuracy'] * 100:.2f} % | "
            f"[{r['acc_ci_low'] * 100:.1f} ; {r['acc_ci_high'] * 100:.1f}] | {r['macro_f1'] * 100:.2f} % | {delta} | {pval} | "
            f"{r['mean_classifier_calls']:.1f} | {r['mean_latency_ms']:.1f} |")
    (output / "robustness_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--perturbations", default=",".join(DEFAULT_SEVERITIES),
                        help="liste séparée par des virgules ; 'none' pour l'image propre seulement")
    parser.add_argument("--max-per-class", type=int, default=None, help="sous-échantillon stratifié (budget CPU)")
    parser.add_argument("--grid", action="store_true", help="ajoute la recherche en grille (confiance max + oracle) sur l'image propre")
    parser.add_argument("--seed", type=int, default=42,
                        help="seed des perturbations, des recadrages aléatoires et du bootstrap")
    parser.add_argument("--policy-seed", type=int, default=None,
                        help="seed d'entraînement de la politique évaluée (distincte de --seed)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--window-ratio", type=float, default=0.75)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--train-metrics", type=Path, default=None, help="train_metrics.csv du run REINFORCE")
    parser.add_argument("--eval-metrics", type=Path, default=None, help="eval_metrics.csv du run REINFORCE")
    args = parser.parse_args()

    import torch
    from src.agents.reinforce import ReinforceAgent, act_in_env
    from src.environment.data import ImagePathDataset
    from src.environment.region_selection import RegionSelectionEnv
    from src.models.classifier import SceneClassifier

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.manifest, args.split, args.max_per_class, args.seed)
    classes = sorted({row["label"] for row in rows})
    classifier = SceneClassifier(args.classifier, device=args.device)
    if list(classifier.class_names) != classes:
        raise SystemExit(f"class order mismatch: {classifier.class_names} vs {classes}")
    policy = ReinforceAgent.load(args.policy, device=args.device)
    root = args.data_root.resolve()
    paths = []
    for row in rows:
        path = (root / row["filepath"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise SystemExit(f"invalid image path {row['filepath']!r}")
        paths.append(path)
    truth = [classes.index(row["label"]) for row in rows]
    base_images = ImagePathDataset(paths)

    def predict(image):
        probs = classifier.predict(image)
        return [probs[name] for name in classes]

    def act(observation):
        return policy.act(observation, deterministic=True)

    def make_env(images):
        v2 = policy.config.mask_invalid_actions
        return RegionSelectionEnv(images=images, classifier=classifier, labels=None, reward_mode="confidence",
                                  initial_window_ratio=1.0 if v2 else args.window_ratio, max_steps=args.max_steps,
                                  relative_reward=v2, enforce_action_mask=v2)

    names = [] if args.perturbations.strip().lower() == "none" else [n.strip() for n in args.perturbations.split(",") if n.strip()]
    conditions = condition_grid(names)
    table_rows, all_summaries = [], {}
    started = time.perf_counter()
    records_by_condition = {}
    for name, severity in conditions:
        label = name if severity is None else f"{name}@{severity:g}"
        images = PerturbedImages(base_images, name, severity, seed=args.seed)
        t0 = time.perf_counter()
        records = evaluate_images(images, predict=predict, act=act, make_env=make_env,
                                  window_ratio=args.window_ratio, seed=args.seed,
                                  act_with_env=lambda obs, env: act_in_env(policy, obs, env, True),
                                  labels=truth if (args.grid and name == "clean") else None,
                                  with_grid=args.grid and name == "clean")
        summary = summarize(records, truth, classes, seed=args.seed)
        summary.update(condition=label, perturbation=name, severity=severity, seconds=time.perf_counter() - t0)
        all_summaries[label] = summary
        records_by_condition[label] = records
        (args.output_dir / f"records_{label.replace('@', '_')}.json").write_text(
            json.dumps([{**r, "filepath": rows[r["index"]]["filepath"], "truth": truth[r["index"]]} for r in records]),
            encoding="utf-8")
        for method, metrics in summary["methods"].items():
            paired = summary["paired_vs_full_image"].get(method)
            table_rows.append({
                "condition": label, "perturbation": name, "severity": "" if severity is None else severity,
                "method": method, "images": metrics["images"], "accuracy": metrics["accuracy"],
                "acc_ci_low": metrics["accuracy_ci95"][0], "acc_ci_high": metrics["accuracy_ci95"][1],
                "macro_precision": metrics["macro_precision"], "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"], "mean_latency_ms": metrics["mean_latency_ms"],
                "mean_classifier_calls": metrics["mean_classifier_calls"], "mean_steps": metrics.get("mean_steps", 0.0),
                "delta_vs_full": "" if paired is None else paired["accuracy_delta"]["delta"],
                "delta_ci_low": "" if paired is None else paired["accuracy_delta"]["ci95"][0],
                "delta_ci_high": "" if paired is None else paired["accuracy_delta"]["ci95"][1],
                "mcnemar_p": "" if paired is None else paired["mcnemar_p"],
                "only_full_correct": "" if paired is None else paired["only_a_correct"],
                "only_method_correct": "" if paired is None else paired["only_b_correct"],
            })
        acc = {m: round(v["accuracy"] * 100, 2) for m, v in summary["methods"].items()}
        print(json.dumps({"condition": label, "accuracy_%": acc, "seconds": round(summary["seconds"], 1)}), flush=True)

    write_table(table_rows, args.output_dir)
    meta = {
        "split": args.split, "images": len(rows), "seed": args.seed,
        "policy_seed": args.policy_seed, "window_ratio": args.window_ratio,
        "max_steps": args.max_steps, "policy_mode": "deterministic",
        "policy_initial_window_ratio": 1.0 if policy.config.mask_invalid_actions else args.window_ratio, "conditions": [c for c in all_summaries],
        "severities": {k: list(v) for k, v in DEFAULT_SEVERITIES.items()},
        "max_per_class": args.max_per_class, "test_used_for_selection": False,
        "classifier_sha256": sha256(args.classifier), "policy_sha256": sha256(args.policy),
        "manifest_sha256": sha256(args.manifest), "hardware": hardware_info(),
        "total_seconds": time.perf_counter() - started,
    }
    (args.output_dir / "r4_summary.json").write_text(
        json.dumps({"meta": meta, "conditions": all_summaries}, indent=2), encoding="utf-8")

    figures = args.output_dir / "figures"
    plots.plot_method_comparison(all_summaries["clean"], figures / "01_comparaison_methodes.png")
    plots.plot_confusions(all_summaries["clean"], figures / "02_matrices_confusion.png")
    plots.plot_robustness(table_rows, figures / "03_robustesse.png")
    plots.plot_delta_vs_cnn(table_rows, figures / "04_delta_reinforce_vs_cnn.png")
    plots.plot_action_histogram(records_by_condition["clean"], figures / "05_actions_reinforce.png")
    if args.train_metrics and args.train_metrics.is_file():
        plots.plot_training_curves(args.train_metrics, figures / "06_convergence_reinforce.png", args.eval_metrics)

    # Galerie succès/échecs sur l'image propre et la condition la plus dure pour le CNN.
    def gallery(label: str, out_name: str) -> None:
        records = records_by_condition[label]
        groups = {
            "RL corrige le CNN": [r for r in records if r["pred"]["reinforce"] == truth[r["index"]] != r["pred"]["full_image"]],
            "RL dégrade le CNN": [r for r in records if r["pred"]["full_image"] == truth[r["index"]] != r["pred"]["reinforce"]],
            "Échec commun": [r for r in records if r["pred"]["full_image"] != truth[r["index"]] and r["pred"]["reinforce"] != truth[r["index"]]],
        }
        examples = []
        name, _, sev = label.partition("@")
        for title, group in groups.items():
            for r in group[:4]:
                image = PerturbedImages(base_images, name, float(sev) if sev else None, seed=args.seed)[r["index"]]
                examples.append({"image": image, "truth": truth[r["index"]], "pred": r["pred"], "box": r["box"],
                                 "title": f"{title} ({label})"})
        plots.plot_examples(examples, figures / out_name, classes)

    gallery("clean", "07_exemples_propre.png")
    perturbed = [k for k in all_summaries if k != "clean"]
    if perturbed:
        hardest = min(perturbed, key=lambda k: all_summaries[k]["methods"]["full_image"]["accuracy"])
        gallery(hardest, "08_exemples_perturbation_la_plus_dure.png")
    print(json.dumps({"output": str(args.output_dir), "total_seconds": round(meta["total_seconds"], 1)}))


if __name__ == "__main__":
    main()
