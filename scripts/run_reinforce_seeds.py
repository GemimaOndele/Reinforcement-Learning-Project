"""Lance plusieurs expériences REINFORCE et agrège les métriques validation."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path


def summarize_runs(reports: list[dict]) -> dict:
    if not reports:
        raise ValueError("Au moins un rapport d'expérience est requis")
    for key in ("classifier_sha256", "manifest_sha256"):
        if len({report[key] for report in reports}) != 1:
            raise ValueError(f"Les expériences n'utilisent pas le même {key}")
    metrics = ("accuracy", "macro_f1", "mean_steps", "stop_episode_fraction")
    summary = {}
    for metric in metrics:
        values = [float(report["full_validation"][metric]) for report in reports]
        summary[metric] = {
            "mean": statistics.fmean(values),
            "std": statistics.pstdev(values),
            "values": values,
        }
    # R3 v2 makes two inferences at reset, then one per action.
    call_values = [
        float(report["full_validation"]["mean_steps"]) + float(report.get("classifier_calls_at_reset", 1))
        for report in reports
    ]
    summary["mean_classifier_calls"] = {
        "mean": statistics.fmean(call_values),
        "std": statistics.pstdev(call_values),
        "values": call_values,
    }
    summary["seeds"] = [int(report["seed"]) for report in reports]
    summary["runs"] = len(reports)
    summary["classifier_sha256"] = reports[0]["classifier_sha256"]
    summary["manifest_sha256"] = reports[0]["manifest_sha256"]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--eval-every-updates", type=int, default=25)
    parser.add_argument("--validation-limit", type=int, default=300)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--exploration-v2", action="store_true")
    parser.add_argument("--entropy-coef", type=float, default=.01)
    args = parser.parse_args()
    try:
        seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    except ValueError as exc:
        parser.error(f"Seeds invalides : {exc}")
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error("--seeds doit contenir au moins une seed unique")
    if min(args.episodes, args.batch_size, args.eval_episodes,
           args.eval_every_updates, args.max_steps) < 1 or args.validation_limit < 0:
        parser.error("Budget expérimental invalide")

    root = Path(__file__).resolve().parents[1]
    runner = root / "scripts" / "run_reinforce_intel.py"
    args.output_root.mkdir(parents=True, exist_ok=True)
    reports = []
    for seed in seeds:
        run_dir = args.output_root / f"seed_{seed}"
        command = [
            sys.executable, str(runner),
            "--data-root", str(args.data_root.resolve()),
            "--manifest", str(args.manifest.resolve()),
            "--classifier", str(args.classifier.resolve()),
            "--output-dir", str(run_dir.resolve()),
            "--seed", str(seed), "--episodes", str(args.episodes),
            "--batch-size", str(args.batch_size),
            "--eval-episodes", str(args.eval_episodes),
            "--eval-every-updates", str(args.eval_every_updates),
            "--validation-limit", str(args.validation_limit),
            "--max-steps", str(args.max_steps), "--device", args.device,
        ]
        if args.exploration_v2:
            command += ["--exploration-v2", "--entropy-coef", str(args.entropy_coef)]
        subprocess.run(command, check=True, cwd=root)
        report_path = run_dir / "validation_selection.json"
        if not report_path.is_file():
            raise RuntimeError(f"Rapport absent après la seed {seed}: {report_path}")
        reports.append(json.loads(report_path.read_text(encoding="utf-8")))

    summary = summarize_runs(reports)
    (args.output_root / "seed_results.json").write_text(
        json.dumps(reports, indent=2), encoding="utf-8"
    )
    (args.output_root / "seed_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
