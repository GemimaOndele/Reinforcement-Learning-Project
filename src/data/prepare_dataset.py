"""Build a reproducible manifest; keep seg_test untouched."""
import argparse, csv
from pathlib import Path
from sklearn.model_selection import train_test_split
EXTENSIONS={".jpg",".jpeg",".png",".bmp",".webp"}
def scan(root,folder,split):
    base=root/folder
    if not base.is_dir(): raise FileNotFoundError(base)
    # Kaggle ZIPs commonly contain seg_train/seg_train/<class> and
    # seg_test/seg_test/<class>; also accept the flattened layout.
    nested=base/folder
    if nested.is_dir(): base=nested
    rows=[]
    for c in sorted(p for p in base.iterdir() if p.is_dir()):
        for f in sorted(c.rglob("*")):
            if f.is_file() and f.suffix.lower() in EXTENSIONS:
                rows.append({"filepath":f.relative_to(root).as_posix(),"label":c.name,"split":split,"source":folder})
    if not rows: raise ValueError(f"No images found in {base}")
    return rows
def build_manifest(root,validation_fraction=0.2,seed=42):
    if not 0<validation_fraction<1: raise ValueError("validation_fraction must be between 0 and 1")
    train,test=scan(root,"seg_train","train"),scan(root,"seg_test","test")
    classes=sorted({r["label"] for r in train})
    if len(classes)!=6 or {r["label"] for r in test}!=set(classes):
        raise ValueError(f"Expected matching six classes; train={classes}")
    ti,vi=train_test_split(range(len(train)),test_size=validation_fraction,random_state=seed,
                           stratify=[r["label"] for r in train])
    rows=[train[i] for i in ti]+[{**train[i],"split":"validation"} for i in vi]+test
    paths={s:{r["filepath"] for r in rows if r["split"]==s} for s in ("train","validation","test")}
    if paths["train"]&paths["validation"] or (paths["train"]|paths["validation"])&paths["test"]:
        raise RuntimeError("Data leakage detected")
    return sorted(rows,key=lambda r:(r["split"],r["label"],r["filepath"]))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path("outputs/data_manifest.csv"))
    p.add_argument("--validation-fraction",type=float,default=.2);p.add_argument("--seed",type=int,default=42)
    a=p.parse_args();rows=build_manifest(a.data_root,a.validation_fraction,a.seed)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["filepath","label","split","source"]);w.writeheader();w.writerows(rows)
    for s in ("train","validation","test"): print(f"{s}: {sum(r['split']==s for r in rows)} images")
    print(f"Manifest: {a.output}")
if __name__=="__main__": main()
