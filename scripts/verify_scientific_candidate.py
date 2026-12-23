"""Verify the frozen scientific artifact before loading or publishing it."""
import argparse, hashlib, json
from pathlib import Path
HASHES={"models/resnet18_best.pt":"9791a7b19d3af9bd3c59a8de924cae43b73d9485d2e8887fb6f1a036192fd6ca",
        "models/best_reinforce_checkpoint.pt":"e9251e76955b0d49adb0a8a6b18dc7903a2bb2a6b6fc7ecf90b2b1d87ad0e219",
        "results/data_manifest.csv":"ada7aea40f3f4366128868e57536b7ebf5c8403f68abff6f625b3ab51da819c9"}
def verify(root):
    for name,expected in HASHES.items():
        with (root/name).open("rb") as f: actual=hashlib.file_digest(f,"sha256").hexdigest()
        if actual!=expected: raise ValueError("Hash mismatch: "+name)
    select=json.loads((root/"results/validation_selection.json").read_text())
    comp=json.loads((root/"results/final_comparison.json").read_text())
    prov=json.loads((root/"results/pipeline_provenance.json").read_text())
    if select["classifier_sha256"]!=HASHES["models/resnet18_best.pt"] or select["selected_policy_sha256"]!=HASHES["models/best_reinforce_checkpoint.pt"] or select["manifest_sha256"]!=HASHES["results/data_manifest.csv"] or select["test_used_for_selection"] is not False:
        raise ValueError("Invalid selection provenance")
    if comp["split"]!="test" or comp["images"]!=3000 or comp["cnn_sha256"]!=HASHES["models/resnet18_best.pt"] or comp["policy_sha256"]!=HASHES["models/best_reinforce_checkpoint.pt"]:
        raise ValueError("Invalid comparison provenance")
    if prov["commit"]!="bd3b78c6dbf60772e154f6a08f5af920f9d5c5e3":
        raise ValueError("Unexpected training commit")
    print("Verified scientific candidate artifact, 3 hashes and provenance")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);verify(p.parse_args().root)
