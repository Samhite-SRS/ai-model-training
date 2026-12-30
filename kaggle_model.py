"""Load the optional local ResNet-18 checkpoint exported by the training notebook."""
import torch
from torchvision import models, transforms


class KaggleModel:
    def __init__(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["architecture"] != "resnet18" or state["image_size"] != 224:
            raise ValueError("Expected ResNet-18 with 224px input")
        mapping = state["class_to_idx"]
        if set(mapping) != {"regular_glasses", "safety_glasses", "no_eyewear"} or sorted(mapping.values()) != [0, 1, 2]:
            raise ValueError("Unexpected eyewear class mapping")
        self.classes = sorted(mapping, key=mapping.get)
        self.net = models.resnet18(weights=None, num_classes=3)
        self.net.load_state_dict(state["model_state_dict"])
        self.net.eval()
        self.prepare = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])

    @torch.inference_mode()
    def predict(self, crop):
        scores = self.net(self.prepare(crop).unsqueeze(0))[0].softmax(0)
        if not torch.isfinite(scores).all():
            raise ValueError("Invalid prediction")
        index = scores.argmax().item()
        return {"label": self.classes[index], "score": scores[index].item()}
