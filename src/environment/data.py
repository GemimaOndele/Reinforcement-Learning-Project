"""Local loader for the six-class Intel Image Classification layout."""
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_CLASS_NAMES = (
    "buildings", "forest", "glacier", "mountain", "sea", "street"
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ImagePathDataset:
    """Lazy RGB image sequence backed by paths; decodes only on indexing."""

    def __init__(self, paths):
        self.paths = tuple(Path(path).expanduser() for path in paths)
        if not self.paths:
            raise ValueError("paths must contain at least one image")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        # Handle slices before indexing the tuple: tuple[slice] is a tuple,
        # not a path, and must not be passed to Image.open().
        if isinstance(index, slice):
            return [self[item] for item in range(*index.indices(len(self)))]
        path = self.paths[index]
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)


def load_images_from_class_folders(root, class_names=DEFAULT_CLASS_NAMES):
    """Return RGB arrays and labels from root/class_name/* in class_names order."""
    root = Path(root).expanduser()
    if len(class_names) != 6 or len(set(class_names)) != 6:
        raise ValueError("class_names must contain six unique class names")
    images, labels = [], []
    for class_index, class_name in enumerate(class_names):
        folder = root / class_name
        if not folder.is_dir():
            raise FileNotFoundError(f"missing class directory: {folder}")
        paths = sorted(
            path for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not paths:
            raise ValueError(f"no supported images found in {folder}")
        for path in paths:
            with Image.open(path) as image:
                images.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
                labels.append(class_index)
    return images, np.asarray(labels, dtype=np.int64)
