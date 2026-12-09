"""Candidate-only manifest correction, preserving every official test row.

For byte-identical images crossing splits, keep the highest-priority split:
test > validation > train. Remove the lower-priority copies; never move rows.
Retain all within-split duplicates, report them separately. This audit detects
exact file-byte duplicates, not all visually equivalent images.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

PRIORITY={"train":0,"validation":1,"test":2}
CLASSES={"buildings","forest","glacier","mountain","sea","street"}

def correct(root, source, output, report):
    root=root.resolve()
    with source.open(newline="",encoding="utf-8") as f:
        reader=csv.DictReader(f); fields=reader.fieldnames; rows=list(reader)
    groups=defaultdict(list)
    for row in rows:
        path=(root/row["filepath"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Invalid image path: "+row["filepath"])
        if row["split"] not in PRIORITY or row["label"] not in CLASSES:
            raise ValueError("Unexpected split/class")
        with path.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
        groups[digest].append(row)
    removed=[]; conflicts=[]; within=0
    for digest, items in groups.items():
        splits={r["split"] for r in items}
        if len(items)>1:
            within += len(items)-len(splits)
        if len({r["label"] for r in items})>1:
            conflicts.append({"sha256":digest,"rows":items})
        if len(splits)>1:
            winner=max(splits,key=PRIORITY.get)
            removed.extend({"sha256":digest,"kept_split":winner,**r} for r in items if r["split"]!=winner)
    excluded={r["filepath"] for r in removed}
    retained=[r for r in rows if r["filepath"] not in excluded]
    assert [r for r in rows if r["split"]=="test"]==[r for r in retained if r["split"]=="test"]
    for s in PRIORITY:
        if {r["label"] for r in retained if r["split"]==s}!=CLASSES:
            raise ValueError("Correction removed a required class in "+s)
    with output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(retained)
    evidence={"scope":"candidate_only","policy":"test > validation > train; remove lower-priority identical bytes; never move rows",
              "before":dict(Counter(r["split"] for r in rows)),
              "after":dict(Counter(r["split"] for r in retained)),
              "removed":removed,"removed_count":len(removed),
              "label_conflicts":conflicts,"within_split_duplicate_copies":within,
              "official_test_unchanged":True,
              "original_manifest_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
              "corrected_manifest_sha256":hashlib.sha256(output.read_bytes()).hexdigest()}
    report.write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in evidence.items() if k not in ("removed","label_conflicts")},indent=2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    a=p.parse_args()
    correct(a.data_root,a.source,a.output,a.report)
