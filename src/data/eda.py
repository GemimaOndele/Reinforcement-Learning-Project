"""Inspect image counts, dimensions and modes without changing the dataset."""
import argparse,json
from collections import Counter
from pathlib import Path
from PIL import Image
EXTENSIONS={".jpg",".jpeg",".png",".bmp",".webp"}
def inspect_dataset(root:Path):
    report={"dataset_root":str(root),"splits":{}}
    for split in ("seg_train","seg_test"):
        base=root/split
        if not base.is_dir():raise FileNotFoundError(f"Missing directory: {base}")
        nested=base/split
        if nested.is_dir():base=nested
        classes={};widths=[];heights=[];modes=Counter();unreadable=[]
        for class_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            images=sorted(p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
            classes[class_dir.name]=len(images)
            for path in images:
                try:
                    with Image.open(path) as image:
                        image.verify()
                    with Image.open(path) as image:
                        widths.append(image.width);heights.append(image.height);modes[image.mode]+=1
                except Exception:unreadable.append(str(path))
        report["splits"][split]={"total_images":sum(classes.values()),"class_counts":classes,
            "width_range":[min(widths),max(widths)] if widths else None,
            "height_range":[min(heights),max(heights)] if heights else None,
            "image_modes":dict(modes),"unreadable_images":unreadable}
    return report
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path("outputs/eda_report.json"));a=p.parse_args()
    report=inspect_dataset(a.data_root);a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2))
if __name__=="__main__":main()
