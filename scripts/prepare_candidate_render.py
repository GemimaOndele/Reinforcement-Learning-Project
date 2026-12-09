"""Download the verified seed42 candidate release for deployment (no secrets)."""
import hashlib, json, shutil, time, urllib.request, zipfile
from pathlib import Path
from verify_scientific_candidate import verify
ROOT=Path(__file__).resolve().parents[1]
URL="https://github.com/GemimaOndele/Reinforcement-Learning-Project/releases/download/scientific-candidate-seed42-bd3b78c/scenefocus-seed42-runtime.zip"
target=ROOT/"candidate"
archive=ROOT/"candidate-runtime.zip"
for attempt in range(12):
    try:
        with urllib.request.urlopen(URL,timeout=60) as response,archive.open("wb") as out:
            shutil.copyfileobj(response,out)
        break
    except Exception:
        if attempt==11: raise
        time.sleep(20)
with zipfile.ZipFile(archive) as z:
    for info in z.infolist():
        path=(target/info.filename).resolve()
        if not path.is_relative_to(target.resolve()):
            raise ValueError("Invalid archive path")
    z.extractall(target)
verify(target)
for path in ("outputs","results/reinforce/seed42"):
    (ROOT/path).mkdir(parents=True,exist_ok=True)
shutil.copyfile(target/"results/test_metrics.json",ROOT/"outputs/test_metrics.json")
for file in (target/"results/reinforce_run").iterdir():
    if file.suffix in (".csv",".json"): shutil.copyfile(file,ROOT/"results/reinforce/seed42"/file.name)
shutil.copyfile(target/"results/validation_selection.json",ROOT/"results/reinforce/seed42/validation_selection.json")
archive.unlink()
print("Verified trained candidate prepared for Render.")
