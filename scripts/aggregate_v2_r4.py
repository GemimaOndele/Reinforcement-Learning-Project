"""Aggregate per-policy-seed R4 outputs without mixing perturbation and policy seeds."""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("r4-artifacts")
OUTPUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("r4-aggregate")
OUTPUT.mkdir(parents=True, exist_ok=True)

summaries = []
for path in sorted(ROOT.glob("*/r4_summary.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    meta = payload["meta"]
    policy_seed = meta.get("policy_seed")
    if policy_seed not in (42, 43, 44):
        raise SystemExit(f"Missing/invalid policy_seed in {path}: {policy_seed!r}")
    summaries.append((int(policy_seed), payload))

seeds = [seed for seed, _ in summaries]
if sorted(seeds) != [42, 43, 44] or len(set(seeds)) != 3:
    raise SystemExit(f"Expected exactly one R4 report for policy seeds 42,43,44; found {seeds}")

reference = summaries[0][1]["meta"]
reference_conditions = set(summaries[0][1]["conditions"])
for policy_seed, payload in summaries[1:]:
    meta = payload["meta"]
    for key in ("classifier_sha256", "manifest_sha256", "split", "images"):
        if meta.get(key) != reference.get(key):
            raise SystemExit(f"Inconsistent {key} for policy seed {policy_seed}")
    if meta.get("seed") != reference.get("seed"):
        raise SystemExit("Perturbation/bootstrap seed must be identical across policy seeds")
    if set(payload["conditions"]) != reference_conditions:
        raise SystemExit(f"Inconsistent perturbation conditions for policy seed {policy_seed}")

def aggregate(values):
    values = [float(value) for value in values if value is not None]
    return {
        "mean": statistics.fmean(values) if values else None,
        "sample_std": statistics.stdev(values) if len(values) > 1 else None,
    }

rows = []
for condition in sorted(reference_conditions):
    method_names = sorted(summaries[0][1]["conditions"][condition]["methods"])
    for method in method_names:
        per_seed = []
        for policy_seed, payload in summaries:
            summary = payload["conditions"][condition]
            metrics = summary["methods"][method]
            paired = summary.get("paired_vs_full_image", {}).get(method)
            per_seed.append({
                "policy_seed": policy_seed,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "delta_vs_full": None if paired is None else paired["accuracy_delta"]["delta"],
                "changed_final_roi_fraction": metrics.get("changed_final_roi_fraction"),
                "changed_final_roi_accuracy": metrics.get("changed_final_roi_accuracy"),
            })
        rows.append({
            "condition": condition,
            "method": method,
            "policy_seeds": seeds,
            "accuracy": aggregate([item["accuracy"] for item in per_seed]),
            "macro_f1": aggregate([item["macro_f1"] for item in per_seed]),
            "delta_vs_full": aggregate([item["delta_vs_full"] for item in per_seed]),
            "changed_final_roi_fraction": aggregate(
                [item["changed_final_roi_fraction"] for item in per_seed]
            ),
            "changed_final_roi_accuracy": aggregate(
                [item["changed_final_roi_accuracy"] for item in per_seed]
            ),
            "per_seed": per_seed,
        })

result = {
    "policy_seeds": seeds,
    "n_seeds": len(seeds),
    "perturbation_bootstrap_seed": reference["seed"],
    "classifier_sha256": reference["classifier_sha256"],
    "manifest_sha256": reference["manifest_sha256"],
    "split": reference["split"],
    "images": reference["images"],
    "dispersion": "sample standard deviation (n=3); no confidence interval over seeds",
    "test_used_for_selection": False,
    "rows": rows,
}
(OUTPUT / "r4_multi_seed_summary.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8"
)

fields = [
    "condition", "method", "policy_seeds",
    "accuracy_mean", "accuracy_sample_std",
    "macro_f1_mean", "macro_f1_sample_std",
    "delta_vs_full_mean", "delta_vs_full_sample_std",
    "changed_final_roi_fraction_mean", "changed_final_roi_fraction_sample_std",
    "changed_final_roi_accuracy_mean", "changed_final_roi_accuracy_sample_std",
]
with (OUTPUT / "r4_multi_seed_summary.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        record = {
            "condition": row["condition"],
            "method": row["method"],
            "policy_seeds": ",".join(map(str, seeds)),
        }
        for key in (
            "accuracy", "macro_f1", "delta_vs_full",
            "changed_final_roi_fraction", "changed_final_roi_accuracy",
        ):
            record[f"{key}_mean"] = row[key]["mean"]
            record[f"{key}_sample_std"] = row[key]["sample_std"]
        writer.writerow(record)

def fmt(metric):
    if metric["mean"] is None:
        return "—"
    std = "—" if metric["sample_std"] is None else f'{metric["sample_std"] * 100:.2f}'
    return f'{metric["mean"] * 100:.2f} ± {std}'

lines = [
    "# R4 — synthèse multi-seeds V2",
    "",
    "Seeds de politique : 42, 43, 44. Seed perturbations/bootstrap : "
    + str(reference["seed"]) + ".",
    "Dispersion : écart-type d'échantillon (n=3), sans intervalle de confiance entre seeds.",
    "Même checkpoint CNN et même manifeste pour les trois politiques. Le test n'a pas servi à la sélection.",
    "",
    "| Condition | Méthode | Accuracy moyenne ± σ | F1 macro moyenne ± σ | Δ accuracy vs CNN moyenne ± σ | ROI modifiée, fraction moyenne ± σ | Accuracy ROI modifiée moyenne ± σ |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for row in rows:
    lines.append(
        f'| {row["condition"]} | {row["method"]} | {fmt(row["accuracy"])} | '
        f'{fmt(row["macro_f1"])} | {fmt(row["delta_vs_full"])} | '
        f'{fmt(row["changed_final_roi_fraction"])} | {fmt(row["changed_final_roi_accuracy"])} |'
    )
(OUTPUT / "r4_multi_seed_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Aggregated {len(summaries)} policy seeds into {OUTPUT}")
