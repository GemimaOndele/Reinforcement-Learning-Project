"""Evaluate the frozen classifier on the untouched official test split."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import torch
from PIL import Image
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,f1_score
from torch.utils.data import Dataset,DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.models.classifier import SceneClassifier,inference_transform

def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()

def verify_checkpoint_manifest(checkpoint_path, manifest_sha256):
    try:
        checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=True)
    except TypeError:
        checkpoint=torch.load(checkpoint_path,map_location="cpu")
    expected=checkpoint.get("manifest_sha256")
    if expected is not None and expected!=manifest_sha256:
        raise ValueError("Manifest SHA-256 does not match the manifest used to train this checkpoint")
    return expected
class TestDataset(Dataset):
    def __init__(self,root,rows,classes):
        self.root,self.rows=root,rows;self.mapping={n:i for i,n in enumerate(classes)};self.transform=inference_transform()
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(self.root/r["filepath"]) as im:x=self.transform(im.convert("RGB"))
        return x,self.mapping[r["label"]]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=Path("outputs/data_manifest.csv"));p.add_argument("--checkpoint",type=Path,default=Path("outputs/resnet18_best.pt"))
    p.add_argument("--output",type=Path,default=Path("outputs/test_metrics.json"));p.add_argument("--batch-size",type=int,default=32);a=p.parse_args()
    with a.manifest.open(newline="",encoding="utf-8") as f:rows=[r for r in csv.DictReader(f) if r["split"]=="test"]
    if not rows:raise ValueError("No official test rows found")
    manifest_sha256=sha256_file(a.manifest)
    verify_checkpoint_manifest(a.checkpoint,manifest_sha256)
    checkpoint_sha256=sha256_file(a.checkpoint)
    clf=SceneClassifier(a.checkpoint);loader=DataLoader(TestDataset(a.data_root,rows,clf.class_names),batch_size=a.batch_size,shuffle=False)
    truth=[];pred=[]
    with torch.inference_mode():
        for x,y in loader:pred.extend(clf.model(x.to(clf.device)).argmax(1).cpu().tolist());truth.extend(y.tolist())
    result={"accuracy":float(accuracy_score(truth,pred)),"macro_f1":float(f1_score(truth,pred,average="macro")),
            "classification_report":classification_report(truth,pred,target_names=clf.class_names,output_dict=True,zero_division=0),
            "confusion_matrix":confusion_matrix(truth,pred,labels=list(range(len(clf.class_names)))).tolist(),
            "class_names":clf.class_names,"test_images":len(rows),"checkpoint":str(a.checkpoint),
            "checkpoint_sha256":checkpoint_sha256,"manifest_sha256":manifest_sha256}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("accuracy","macro_f1","test_images")},indent=2));print(f"Full metrics: {a.output}")
if __name__=="__main__":main()
