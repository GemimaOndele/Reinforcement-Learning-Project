"""Shared ResNet18 classifier and prediction API for RL agents."""
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

def inference_transform():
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
    """predict(image RGB) returns a probability for each of the six classes."""
    def __init__(self, checkpoint_path, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.class_names = list(checkpoint["class_names"])
        self.model = build_resnet18(len(self.class_names), pretrained=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()
        self.transform = inference_transform()

    def predict(self, image):
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image.astype(np.uint8))
        image = image.convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probs = torch.softmax(self.model(tensor), dim=1)[0].cpu().tolist()
        return {name: float(prob) for name, prob in zip(self.class_names, probs)}

    def predict_top1(self, image):
        probabilities = self.predict(image)
        label = max(probabilities, key=probabilities.get)
        return label, probabilities[label]
