"""Gymnasium environments for sequential image-region selection."""
from .data import DEFAULT_CLASS_NAMES, ImagePathDataset, load_images_from_class_folders
from .factory import create_env_from_manifest
from .region_selection import Action, RegionSelectionEnv
from .visualization import plot_trajectory
from .trajectory_metrics import summarize_episode_metrics, summarize_trajectory

__all__ = [
    "Action",
    "DEFAULT_CLASS_NAMES",
    "ImagePathDataset",
    "RegionSelectionEnv",
    "load_images_from_class_folders",
    "create_env_from_manifest",
    "plot_trajectory",
    "summarize_episode_metrics",
    "summarize_trajectory",
]
