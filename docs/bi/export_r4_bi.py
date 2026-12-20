"""Export the frozen three-seed R4 test summaries to a BI-ready CSV."""
import argparse
import csv
import json
from pathlib import Path

FIELDS = ["scientific_run_id", "split", "policy_seed", "condition", "method",
          "images", "accuracy", "macro_precision", "macro_recall", "macro_f1",
          "mean_latency_ms", "mean_steps", "mean_classifier_calls", "delta_accuracy_vs_cnn"]

def export(root: Path, output: Path, run_id: str) -> None:
    rows = []
    keys = set()
    for seed in (42, 43, 44):
        data = json.loads((root / f"v2-r4-test-seed-{seed}" / "r4_summary.json").read_text())
        meta = data["meta"]
        if (meta["policy_seed"], meta["split"], meta["images"], meta["test_used_for_selection"]) != (seed, "test", 3000, False):
            raise ValueError(f"Unexpected R4 protocol for seed {seed}")
        for condition, summary in data["conditions"].items():
            methods = summary["methods"]
            for method, metrics in methods.items():
                key = (seed, condition, method)
                if key in keys or metrics["images"] != 3000:
                    raise ValueError(f"Invalid observation: {key}")
                keys.add(key)
                row = {k: metrics.get(k, "") for k in FIELDS}
                row.update(scientific_run_id=run_id, split="test", policy_seed=seed,
                           condition=condition, method=method,
                           delta_accuracy_vs_cnn=metrics["accuracy"] - methods["full_image"]["accuracy"])
                rows.append(row)
    if len(rows) != 162 or len({r["condition"] for r in rows}) != 13:
        raise ValueError("Incomplete R4 results")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run-id", required=True, help="GitHub Actions scientific run ID")
    args = parser.parse_args()
    export(args.artifacts, args.output, args.run_id)
