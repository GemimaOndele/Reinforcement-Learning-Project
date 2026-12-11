"""Train ResNet18 with region-aware crops and select by validation macro F1."""
import argparse,csv,hashlib,json,random,sys
from pathlib import Path
import numpy as np,torch
from PIL import Image
from sklearn.metrics import accuracy_score,f1_score
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.models.classifier import build_resnet18,MEAN,STD

def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()
class ManifestDataset(Dataset):
    def __init__(self,root,rows,mapping,training=False):
        self.root,self.rows,self.mapping=root,rows,mapping
        # Match the crop scales presented by the R3 region-selection environment.
        if training:
            ops = [
                transforms.RandomResizedCrop(224, scale=(0.25, 1.0), ratio=(0.75, 1.33)),
                transforms.RandomHorizontalFlip(),
            ]
        else:
            ops = [transforms.Resize((224, 224))]
        ops += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
        self.transform=transforms.Compose(ops)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(self.root/r["filepath"]) as im: x=self.transform(im.convert("RGB"))
        return x,self.mapping[r["label"]]
def read_split(path,split):
    with path.open(newline="",encoding="utf-8") as f: return [r for r in csv.DictReader(f) if r["split"]==split]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=Path("outputs/data_manifest.csv"));p.add_argument("--output",type=Path,default=Path("outputs/resnet18_best.pt"))
    p.add_argument("--epochs",type=int,default=10);p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--learning-rate",type=float,default=1e-4);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--workers",type=int,default=2);p.add_argument("--no-pretrained",action="store_true")
    p.add_argument("--full-image-only", action="store_true",
                   help="Disable region-aware crop augmentation for a controlled ablation.")
    a=p.parse_args()
    if a.epochs<1 or a.batch_size<1:p.error("epochs and batch-size must be positive")
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    manifest_sha256=sha256_file(a.manifest)
    train,val=read_split(a.manifest,"train"),read_split(a.manifest,"validation")
    if not train or not val: raise ValueError("Manifest needs train and validation rows")
    classes=sorted({r["label"] for r in train})
    if {r["label"] for r in val}!=set(classes): raise ValueError("Train/validation classes differ")
    mapping={n:i for i,n in enumerate(classes)}
    tr=DataLoader(ManifestDataset(a.data_root,train,mapping,not a.full_image_only),batch_size=a.batch_size,shuffle=True,num_workers=a.workers)
    va=DataLoader(ManifestDataset(a.data_root,val,mapping),batch_size=a.batch_size,shuffle=False,num_workers=a.workers)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=build_resnet18(len(classes),not a.no_pretrained).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.learning_rate);criterion=torch.nn.CrossEntropyLoss()
    best=(-1.0, -1.0);history=[]
    for epoch in range(1,a.epochs+1):
        model.train();total=0.
        for x,y in tr:
            x,y=x.to(device),y.to(device);optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(x),y);loss.backward();optimizer.step();total+=loss.item()*y.size(0)
        model.eval();truth=[];pred=[]
        with torch.inference_mode():
            for x,y in va: pred.extend(model(x.to(device)).argmax(1).cpu().tolist());truth.extend(y.tolist())
        acc=float(accuracy_score(truth,pred));row={"epoch":epoch,"train_loss":total/len(train),"val_accuracy":acc,"val_macro_f1":float(f1_score(truth,pred,average="macro"))}
        history.append(row);print(json.dumps(row))
        score = (row["val_macro_f1"], acc)
        if score > best:
            best=score;a.output.parent.mkdir(parents=True,exist_ok=True)
            torch.save({"model_state_dict":model.state_dict(),"class_names":classes,"image_size":224,
                        "normalization":{"mean":list(MEAN),"std":list(STD)},"seed":a.seed,
                        "best_validation_accuracy":acc,"best_validation_macro_f1":row["val_macro_f1"],
                        "training_augmentation":"full_image_only" if a.full_image_only else "region_aware_random_resized_crop",
                        "architecture":"resnet18","manifest_sha256":manifest_sha256},a.output)
    a.output.with_name("training_history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    metadata={"checkpoint":a.output.name,"checkpoint_sha256":sha256_file(a.output),
              "manifest":a.manifest.name,"manifest_sha256":manifest_sha256,
              "seed":a.seed,"epochs_requested":a.epochs,"batch_size":a.batch_size,
              "learning_rate":a.learning_rate,
              "training_augmentation":"full_image_only" if a.full_image_only else "region_aware_random_resized_crop",
              "best_validation_macro_f1":best[0],"best_validation_accuracy":best[1]}
    a.output.with_name("checkpoint_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(f"Best checkpoint: {a.output}")
if __name__=="__main__":main()
