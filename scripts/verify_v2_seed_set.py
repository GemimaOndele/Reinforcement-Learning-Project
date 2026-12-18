"""Freeze the three policies on validation before any new official test evaluation."""
import hashlib
import json
import statistics
import sys
from pathlib import Path
root=Path(sys.argv[1])
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
cnn=sha(root/"cnn/resnet18_best.pt")
manifest=sha(root/"cnn/data_manifest.csv")
reports=[]
for seed in (42,43,44):
    folder=root/f"seed_{seed}"
    r=json.loads((folder/"validation_selection.json").read_text())
    assert r["seed"]==seed and r["episodes"]==5000 and r["exploration_v2"] is True
    assert r["test_used_for_selection"] is False
    assert r["classifier_sha256"]==cnn and r["manifest_sha256"]==manifest
    assert r["selected_policy_sha256"]==sha(folder/"best_reinforce_checkpoint.pt")
    # STOP is masked at the initial full-image state in V2, so a zero first-stop
    # fraction is a construction invariant, not evidence that the policy learned.
    # Track actual ROI changes and their accuracy instead.
    assert 0.0 <= r["full_validation"]["changed_final_roi_fraction"] <= 1.0
    reports.append(r)
assert all(r["selection_indices"]==reports[0]["selection_indices"] for r in reports)
selected=max(reports,key=lambda r:(r["full_validation"]["macro_f1"],r["full_validation"]["accuracy"],-r["full_validation"]["mean_steps"],-r["seed"]))
metrics={}
for name in ("accuracy","macro_f1","mean_steps","first_stop_fraction","changed_final_roi_fraction"):
    values=[float(r["full_validation"][name]) for r in reports]
    metrics[name]={"mean":statistics.fmean(values),"std":statistics.stdev(values),"values":values}
out={"scope":"validation-only-freeze","seeds":[42,43,44],"n_seeds":len(reports),"dispersion":"sample standard deviation (n=3)","cnn_sha256":cnn,"manifest_sha256":manifest,
     "selected_seed":selected["seed"],"selected_policy_sha256":selected["selected_policy_sha256"],"metrics":metrics,
     "test_used_for_selection":False,"note":"No promotion on the basis of test metrics. Intel test was previously observed for v1; v2 test is exploratory."}
(root/"frozen_selection.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
