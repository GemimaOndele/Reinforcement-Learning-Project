"""Run the actual Intel pipeline on an integrated checkout with supplied dataset.
No weights or scientific metrics are generated without running the models."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def run(*args):
    print("RUN:", " ".join(map(str,args)),flush=True)
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--cnn",type=Path)
    group.add_argument("--train-cnn",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--episodes",type=int,default=1000)
    p.add_argument("--device",default="auto")
    p.add_argument("--allow-cross-split-duplicates",action="store_true",
                   help="Only after documenting the protocol with the team; never silently ignore.")
    a=p.parse_args()
    root,manifest,out=a.data_root.resolve(),a.manifest.resolve(),a.output.resolve()
    if not root.is_dir() or not manifest.is_file():
        p.error("Dataset directory and R2 manifest must exist")
    if a.cnn and not a.cnn.is_file():
        p.error("CNN checkpoint not found")
    if out.exists() and any(out.iterdir()):
        p.error("Use an empty output directory")
    out.mkdir(parents=True,exist_ok=True)
    models=out/"models"; models.mkdir()
    results=out/"results"; results.mkdir()
    shutil.copyfile(manifest,results/"data_manifest.csv")
    manifest=results/"data_manifest.csv"
    # Audit identical bytes across splits. Do not silently change the R2 split.
    seen={}; duplicates=[]; counts={}
    with manifest.open(newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f):
            path=(root/row["filepath"]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("Invalid manifest path: "+row["filepath"])
            h=sha(path); split=row["split"]
            counts[split]=counts.get(split,0)+1
            if h in seen and seen[h][0]!=split:
                duplicates.append({"first":seen[h],"other":[split,row["filepath"]]})
            else:
                seen.setdefault(h,(split,row["filepath"]))
    (results/"dataset_integrity.json").write_text(json.dumps({"counts":counts,"cross_split_exact_duplicates":duplicates},indent=2),encoding="utf-8")
    if duplicates and not a.allow_cross_split_duplicates:
        raise SystemExit("Cross-split exact duplicates found; consult dataset_integrity.json and agree on a corrected protocol.")
    cnn=models/"resnet18_best.pt"
    started=time.monotonic()
    if a.train_cnn:
        run("scripts/train_classifier.py","--data-root",root,"--manifest",manifest,
            "--output",cnn,"--epochs",a.epochs,"--seed",a.seed)
        shutil.copyfile(cnn.with_name("training_history.json"),results/"training_history.json")
        cnn.with_name("training_history.json").unlink()
    else:
        shutil.copyfile(a.cnn,cnn)
    # First select the RL policy on validation. Do not evaluate the test yet.
    rl=results/"reinforce_run"
    run("scripts/run_reinforce_intel.py","--data-root",root,"--manifest",manifest,
        "--classifier",cnn,"--output-dir",rl,"--seed",a.seed,"--episodes",a.episodes,
        "--device",a.device,"--preflight")
    run("scripts/run_reinforce_intel.py","--data-root",root,"--manifest",manifest,
        "--classifier",cnn,"--output-dir",rl,"--seed",a.seed,"--episodes",a.episodes,
        "--device",a.device,"--max-steps",10)
    policy=models/"best_reinforce_checkpoint.pt"
    shutil.copyfile(rl/"best_reinforce_checkpoint.pt",policy)
    shutil.copyfile(rl/"validation_selection.json",results/"validation_selection.json")
    # Test evaluation begins only once CNN and policy are fixed.
    run("scripts/evaluate_classifier.py","--data-root",root,"--manifest",manifest,
        "--checkpoint",cnn,"--output",results/"test_metrics.json")
    evaluation=results/"official_test"
    run("-m","scripts.evaluate_region_selection","--data-root",root,"--manifest",manifest,
        "--classifier",cnn,"--policy",policy,"--output-dir",evaluation,
        "--split","test","--seeds",a.seed,"--window-ratio",0.75,"--max-steps",10,"--device",a.device)
    summary=json.loads((evaluation/f"evaluation_seed_{a.seed}.json").read_text())
    # Use the actual evaluator output and add the archive contract alias.
    summary["cnn_sha256"]=summary["classifier_sha256"]
    (results/"final_comparison.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (results/"environment_versions.txt").write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True),encoding="utf-8")
    (results/"pipeline_provenance.json").write_text(json.dumps({
        "commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        "elapsed_seconds":time.monotonic()-started,"seed":a.seed,"episodes":a.episodes,
        "cnn_source":"trained_in_run" if a.train_cnn else "provided_R2_checkpoint",
        "cnn_sha256":sha(cnn),"policy_sha256":sha(policy),
        "cross_split_duplicates":len(duplicates)},indent=2),encoding="utf-8")
    print("Scientific outputs:",out,". PDF, browser receipt and video remain separate.")
if __name__=="__main__":
    main()
