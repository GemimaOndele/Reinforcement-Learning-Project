"""Build the final archive only from a reviewed integrated checkout + explicit evidence directory."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

REQUIRED_CHECKS = (
    "app_https", "prototype_https", "navigation", "real_photo_upload",
    "cnn_six_classes", "reinforce_trajectory", "final_roi", "probability_comparison",
    "noise_blur", "occlusion", "postgres_write", "history_recovery",
    "csv_export", "json_export", "checkpoint_hashes",
)
REQUIRED = (
    "Rapport_SceneFocus_AI.pdf", "models/resnet18_best.pt",
    "models/best_reinforce_checkpoint.pt", "results/validation_selection.json",
    "results/test_metrics.json", "results/final_comparison.json",
    "results/final_receipt.json", "results/data_manifest.csv",
    "results/environment_versions.txt", "demo/SceneFocus_AI_Demonstration.mp4",
)
SOURCE_PREFIXES = ("app/", "src/", "scripts/", "tests/", "docs/", ".github/workflows/", ".streamlit/config.toml")
SOURCE_NAMES = ("README.md", "requirements.txt", "requirements-preview.txt", ".gitignore", "data/README.md")
SOURCE_SUFFIXES = {".py",".md",".txt",".json",".yaml",".yml",".toml",".html",".css",".js",".svg",".ipynb"}
EVIDENCE_SUFFIXES = {".json",".csv",".txt",".png",".jpg",".jpeg",".pdf",".mp4",".pt"}
MAX_SIZE = 1_000_000_000

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def validate(evidence, commit):
    errors = []
    for name in REQUIRED:
        p = evidence/name
        if not p.is_file() or p.is_symlink() or p.stat().st_size == 0:
            errors.append("Missing/empty: "+name)
    captures = evidence/"captures"
    if not captures.is_dir() or not list(captures.glob("*.png")):
        errors.append("No final PNG captures")
    if errors:
        return errors
    try:
        selection = json.loads((evidence/"results/validation_selection.json").read_text(encoding="utf-8"))
        cnn = sha(evidence/"models/resnet18_best.pt")
        policy = sha(evidence/"models/best_reinforce_checkpoint.pt")
        if selection.get("classifier_sha256") != cnn or selection.get("selected_policy_sha256") != policy:
            errors.append("Checkpoint hashes do not match selection report")
        if selection.get("manifest_sha256") != sha(evidence/"results/data_manifest.csv"):
            errors.append("Dataset manifest hash does not match")
        if selection.get("test_used_for_selection") is not False:
            errors.append("Test isolation not confirmed")
        receipt = json.loads((evidence/"results/final_receipt.json").read_text(encoding="utf-8"))
        if receipt.get("scope") != "trained-model-real-photos" or receipt.get("commit") != commit:
            errors.append("Final receipt scope or integrated commit mismatch")
        if receipt.get("cnn_sha256") != cnn or receipt.get("policy_sha256") != policy:
            errors.append("Final receipt model hashes mismatch")
        checks = receipt.get("checks",{})
        errors.extend("Receipt not passed: "+k for k in REQUIRED_CHECKS if checks.get(k) != "passed")
        comparison = json.loads((evidence/"results/final_comparison.json").read_text(encoding="utf-8"))
        if comparison.get("split") != "test" or comparison.get("cnn_sha256") != cnn or comparison.get("policy_sha256") != policy:
            errors.append("Test comparison provenance mismatch")
        if (evidence/"Rapport_SceneFocus_AI.pdf").open("rb").read(5) != b"%PDF-":
            errors.append("Report is not a PDF")
        with (evidence/"demo/SceneFocus_AI_Demonstration.mp4").open("rb") as f:
            if b"ftyp" not in f.read(32):
                errors.append("Video is not an MP4 container")
    except (OSError,ValueError,TypeError,AttributeError) as e:
        errors.append("Invalid evidence metadata: "+str(e))
    return errors

def allowed_source(name):
    p = Path(name)
    if any(part in (".env","secrets.toml","kaggle.json","__pycache__") for part in p.parts):
        return False
    return name in SOURCE_NAMES or (name.startswith(SOURCE_PREFIXES) and p.suffix in SOURCE_SUFFIXES)

def write_entry(z, name, data):
    info=zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0))
    info.compress_type=zipfile.ZIP_DEFLATED
    info.external_attr=0o100644 << 16
    z.writestr(info,data)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=Path("SceneFocus_AI_Rendu_Final.zip"))
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    errors=validate(args.evidence,commit)
    for name in ("src/agents/reinforce.py","src/environment/region_selection.py","src/models/classifier.py","app/streamlit_app.py"):
        result=subprocess.run(["git","cat-file","-e",f"HEAD:{name}"],cwd=root,capture_output=True)
        if result.returncode:
            errors.append("Integrated source missing: "+name)
    if errors:
        print(json.dumps({"ready":False,"commit":commit,"errors":errors},ensure_ascii=False,indent=2))
        raise SystemExit(2)
    if args.check_only:
        print(json.dumps({"ready":True,"commit":commit}))
        return
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite an existing archive")
    raw=subprocess.check_output(["git","archive","--format=zip","HEAD"],cwd=root)
    payload={}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for name in archive.namelist():
            if allowed_source(name) and not name.endswith("/"):
                payload[name]=archive.read(name)
    for p in sorted(args.evidence.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        name=p.relative_to(args.evidence).as_posix()
        if name not in REQUIRED and not (name.startswith(("captures/","results/")) and p.suffix.lower() in EVIDENCE_SUFFIXES):
            continue
        if any(part.startswith(".") or "secret" in part.lower() or "credential" in part.lower() for part in Path(name).parts):
            raise ValueError("Forbidden evidence path")
        if p.stat().st_size > MAX_SIZE:
            raise ValueError("Evidence too large: "+name)
        if name in payload:
            raise ValueError("Duplicate archive entry: "+name)
        payload[name]=p.read_bytes()
    payload["SOURCE_COMMIT.txt"]=(commit+"\n").encode()
    manifest="".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name,data in sorted(payload.items()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temp=args.output.with_suffix(".tmp")
    if temp.exists():
        raise FileExistsError(temp)
    try:
        with zipfile.ZipFile(temp,"x") as z:
            for name,data in sorted(payload.items()):
                write_entry(z,name,data)
            write_entry(z,"MANIFEST_SHA256.txt",manifest.encode())
        with zipfile.ZipFile(temp) as z:
            assert z.testzip() is None
            for name,data in payload.items():
                assert hashlib.sha256(z.read(name)).digest()==hashlib.sha256(data).digest()
        temp.replace(args.output)
    finally:
        if temp.exists():
            temp.unlink()
    print("Archive:",args.output,"SHA-256:",sha(args.output))

if __name__=="__main__":
    main()
