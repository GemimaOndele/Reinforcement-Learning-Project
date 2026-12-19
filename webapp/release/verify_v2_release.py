"""Verify scientific provenance and the V2 policy-diversity gate."""
import hashlib, json, sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
def load(p): return json.loads(p.read_text(encoding="utf-8"))
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
 return h.hexdigest()
cnn=root/"v2-cnn-frozen/resnet18_best.pt"; manifest=root/"v2-cnn-frozen/data_manifest.csv"
freeze=load(root/"v2-validation-freeze/frozen_selection.json")
if freeze.get("scope")!="validation-only-freeze" or freeze.get("seeds")!=[42,43,44] or freeze.get("test_used_for_selection") is not False: raise SystemExit("Invalid validation freeze")
ch,mh=sha(cnn),sha(manifest)
if freeze.get("cnn_sha256")!=ch or freeze.get("manifest_sha256")!=mh: raise SystemExit("Freeze SHA mismatch")
if freeze.get("selected_seed") not in (42,43,44): raise SystemExit("Invalid selected seed")
indices=None; selections=[]
for seed in (42,43,44):
 d=root/f"v2-policy-seed-{seed}"; policy=d/"best_reinforce_checkpoint.pt"; s=load(d/"validation_selection.json")
 if s.get("seed")!=seed or s.get("episodes")!=5000 or s.get("exploration_v2") is not True or s.get("test_used_for_selection") is not False: raise SystemExit(f"Invalid training metadata seed {seed}")
 if s.get("classifier_sha256")!=ch or s.get("manifest_sha256")!=mh or s.get("selected_policy_sha256")!=sha(policy): raise SystemExit(f"Policy provenance mismatch seed {seed}")
 full=s.get("full_validation",{})
 if full.get("directional_first_action_fraction",0)<.05 or full.get("unique_final_roi_count",0)<3: raise SystemExit(f"Policy collapse gate failed seed {seed}")
 if not isinstance(s.get("selection_indices"),list) or not s["selection_indices"]: raise SystemExit(f"Missing validation indices seed {seed}")
 if indices is None: indices=s.get("selection_indices")
 elif s.get("selection_indices")!=indices: raise SystemExit("Validation samples differ across seeds")
 r4=load(root/f"v2-r4-test-seed-{seed}/r4_summary.json"); meta=r4.get("meta",{})
 if meta.get("policy_seed")!=seed or meta.get("split")!="test" or meta.get("images")!=3000: raise SystemExit(f"Invalid R4 scope seed {seed}")
 if meta.get("classifier_sha256")!=ch or meta.get("manifest_sha256")!=mh or meta.get("policy_sha256")!=sha(policy) or meta.get("test_used_for_selection") is not False: raise SystemExit(f"R4 provenance mismatch seed {seed}")
 selections.append(s)
selected=max(selections,key=lambda x:(x["full_validation"]["macro_f1"],x["full_validation"]["accuracy"],-x["full_validation"]["mean_steps"],-x["seed"]))
if selected["seed"]!=freeze["selected_seed"]: raise SystemExit("Frozen seed does not match validation ranking")
if selected["selected_policy_sha256"]!=freeze["selected_policy_sha256"]: raise SystemExit("Frozen policy SHA mismatch")
agg=load(root/"v2-r4-multi-seed-summary/r4_multi_seed_summary.json")
if agg.get("policy_seeds")!=[42,43,44] or agg.get("n_seeds")!=3 or agg.get("split")!="test" or agg.get("images")!=3000: raise SystemExit("Invalid R4 aggregation")
if agg.get("classifier_sha256")!=ch or agg.get("manifest_sha256")!=mh or agg.get("test_used_for_selection") is not False: raise SystemExit("Aggregate provenance mismatch")
print("V2 provenance, 3 policy seeds, diversity gate and R4 aggregate verified.")
