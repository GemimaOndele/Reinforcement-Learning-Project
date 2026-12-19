"""Verify scientific provenance and the V2 policy-diversity gate."""
import hashlib, json, math, statistics, sys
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
indices=None; selections=[]; r4_reports={}
expected_conditions={"clean","blur@1.5","blur@3","brightness@0.4","brightness@1.8","noise@15","noise@35","occlusion@0.15","occlusion@0.3","distractor@0.1","distractor@0.18","jpeg@20","jpeg@8"}
def finite_metric(value, context):
 if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1: raise SystemExit(f"Invalid metric: {context}")
 return float(value)
def same_metric(actual, expected, context):
 if not math.isclose(finite_metric(actual, context),expected,rel_tol=1e-10,abs_tol=1e-12): raise SystemExit(f"Aggregate metric mismatch: {context}")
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
 if meta.get("seed")!=42: raise SystemExit(f"Unexpected perturbation seed {seed}")
 conditions=r4.get("conditions",{})
 if set(conditions)!=expected_conditions: raise SystemExit(f"Incomplete or unexpected R4 conditions seed {seed}")
 for condition, summary in conditions.items():
  methods=summary.get("methods",{})
  if not {"full_image","reinforce"}<=set(methods): raise SystemExit(f"Missing R4 methods seed {seed}, {condition}")
  if seed!=42 and set(methods)!=set(r4_reports[42][condition]["methods"]): raise SystemExit(f"Inconsistent R4 methods seed {seed}, {condition}")
  for method, metrics in methods.items():
   if metrics.get("images")!=3000: raise SystemExit(f"Incomplete R4 sample seed {seed}, {condition}, {method}")
   for metric in ("accuracy","macro_f1"): finite_metric(metrics.get(metric),f"{seed}/{condition}/{method}/{metric}")
 r4_reports[seed]=conditions
 selections.append(s)
selected=max(selections,key=lambda x:(x["full_validation"]["macro_f1"],x["full_validation"]["accuracy"],-x["full_validation"]["mean_steps"],-x["seed"]))
if selected["seed"]!=freeze["selected_seed"]: raise SystemExit("Frozen seed does not match validation ranking")
if selected["selected_policy_sha256"]!=freeze["selected_policy_sha256"]: raise SystemExit("Frozen policy SHA mismatch")
agg=load(root/"v2-r4-multi-seed-summary/r4_multi_seed_summary.json")
if agg.get("policy_seeds")!=[42,43,44] or agg.get("n_seeds")!=3 or agg.get("split")!="test" or agg.get("images")!=3000: raise SystemExit("Invalid R4 aggregation")
if agg.get("classifier_sha256")!=ch or agg.get("manifest_sha256")!=mh or agg.get("test_used_for_selection") is not False: raise SystemExit("Aggregate provenance mismatch")
if agg.get("perturbation_bootstrap_seed")!=42: raise SystemExit("Incorrect aggregate perturbation seed")
expected_rows={(condition,method) for condition,summary in r4_reports[42].items() for method in summary["methods"]}
observed_rows=set()
for row in agg.get("rows",[]):
 key=(row.get("condition"),row.get("method"))
 if key not in expected_rows or key in observed_rows: raise SystemExit(f"Unexpected or duplicate aggregate row: {key}")
 observed_rows.add(key)
 if row.get("policy_seeds")!=[42,43,44]: raise SystemExit(f"Incorrect row seeds: {key}")
 per_seed=row.get("per_seed",[])
 if [item.get("policy_seed") for item in per_seed]!=[42,43,44]: raise SystemExit(f"Missing per-seed evidence: {key}")
 for metric in ("accuracy","macro_f1"):
  values=[r4_reports[seed][key[0]]["methods"][key[1]][metric] for seed in (42,43,44)]
  for item,value in zip(per_seed,values): same_metric(item.get(metric),value,f"{key}/{item['policy_seed']}/{metric}")
  same_metric(row.get(metric,{}).get("mean"),statistics.fmean(values),f"{key}/{metric}/mean")
  same_metric(row.get(metric,{}).get("sample_std"),statistics.stdev(values),f"{key}/{metric}/std")
if observed_rows!=expected_rows: raise SystemExit("Missing aggregate condition/method rows")
print("V2 provenance, three policies, 13 R4 conditions and independent aggregate checks verified.")
