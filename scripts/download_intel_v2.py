"""Download pinned public Intel version and expose its directory to CI."""
import os
from pathlib import Path
import kagglehub

root=Path(kagglehub.dataset_download("puneet6060/intel-image-classification/versions/2")).resolve()
if not (root/"seg_train").is_dir() or not (root/"seg_test").is_dir():
    raise RuntimeError("Unexpected Intel directory layout")
with open(os.environ["GITHUB_ENV"],"a",encoding="utf-8") as f:
    f.write(f"INTEL_ROOT={root}\n")
print("Intel version 2 retrieved.")
