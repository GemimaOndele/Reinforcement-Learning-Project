"""Shared ResNet18 classifier API used by R1, R3 and R4."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

IMAGE_SIZE = 224
CLASS_NAMES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def inference_transform():
    """Single RGB preprocessing contract shared by train and inference."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def build_resnet18(num_classes, pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model


class SceneClassifier:
    """predict(image_rgb) returns {class_name: probability}; never accepts labels."""

    def __init__(self, checkpoint_path, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.class_names = list(checkpoint["class_names"])
        if tuple(self.class_names) != CLASS_NAMES:
            raise ValueError(f"Checkpoint class_names must match {CLASS_NAMES}; received {self.class_names}")
        if checkpoint.get("architecture", "resnet18") != "resnet18":
            raise ValueError("Only ResNet18 checkpoints are supported")
        if checkpoint.get("image_size", IMAGE_SIZE) != IMAGE_SIZE:
            raise ValueError(f"Checkpoint image_size must be {IMAGE_SIZE}")
        normalization = checkpoint.get("normalization")
        if normalization is not None:
            if (tuple(normalization.get("mean", ())) != MEAN or
                    tuple(normalization.get("std", ())) != STD):
                raise ValueError("Checkpoint normalization differs from ImageNet contract")

        self.model = build_resnet18(len(self.class_names), pretrained=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()
        self.transform = inference_transform()

    @staticmethod
    def _to_rgb_pil(image):
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a PIL image or an RGB NumPy array")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("NumPy image must have shape (height, width, 3) in RGB order")
        if not np.issubdtype(image.dtype, np.number):
            raise ValueError("NumPy image pixels must be numeric")
        if not np.isfinite(image).all():
            raise ValueError("NumPy image pixels must be finite")
        if image.min() < 0 or image.max() > 255:
            raise ValueError("NumPy RGB pixel values must be in [0, 255]")
        return Image.fromarray(image.astype(np.uint8, copy=False), mode="RGB")

    def predict(self, image):
        rgb_image = self._to_rgb_pil(image)
        tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
        if probabilities.shape != (len(self.class_names),):
            raise RuntimeError("Classifier returned an unexpected probability shape")
        if not np.isfinite(probabilities).all():
            raise RuntimeError("Classifier returned non-finite probabilities")
        return {name: float(probability) for name, probability in zip(self.class_names, probabilities)}

    def predict_top1(self, image):
        probabilities = self.predict(image)
        label = max(probabilities, key=probabilities.get)
        return label, probabilities[label]
