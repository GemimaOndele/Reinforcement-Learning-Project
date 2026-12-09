"""Dessine une trajectoire exportée par RegionSelectionEnv au format JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from src.environment.visualization import plot_trajectory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Image originale de l'épisode")
    parser.add_argument("--trajectory", type=Path, required=True, help="JSON contenant trajectory ou une liste")
    parser.add_argument("--output", type=Path, required=True, help="PNG de sortie")
    args = parser.parse_args()
    payload = json.loads(args.trajectory.read_text(encoding="utf-8"))
    trajectory = payload.get("trajectory", payload) if isinstance(payload, dict) else payload
    if not isinstance(trajectory, list):
        parser.error("Le JSON doit contenir une liste trajectory")
    plot_trajectory(Image.open(args.image), trajectory, args.output)
    print(f"Visualisation écrite : {args.output}")


if __name__ == "__main__":
    main()
