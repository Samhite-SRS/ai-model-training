"""Compare frozen ResNet-18 and the original edge model on the same face crops."""
import argparse
import hashlib
import json

import joblib
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import SVC
from torchvision.models import resnet18, ResNet18_Weights

from glasses import ROOT, features

DATA = ROOT / "images/face_transfer"
MODEL = ROOT / "people_transfer.joblib"
WEIGHTS = ROOT / "images/weights/resnet18-f37072fd.pth"
LABELS = ["no_eyewear", "safety_glasses"]


def encoder():
    torch.set_num_threads(3)
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec':
        raise ValueError("Unexpected ResNet-18 weights")
    net = resnet18()
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    net.fc = torch.nn.Identity()
    return net.eval()


@torch.inference_mode()
def embed(paths):
    net = encoder()
    transform = ResNet18_Weights.DEFAULT.transforms()
    vectors = []
    for start in range(0, len(paths), 16):
        batch = []
        for path in paths[start:start+16]:
            with Image.open(path) as im:
                batch.append(transform(ImageOps.exif_transpose(im).convert('RGB')))
        vectors.append(net(torch.stack(batch)).numpy())
    return np.concatenate(vectors)


def train():
    rows = json.loads((DATA / "manifest.json").read_text())
    paths = [DATA / row["file"] for row in rows]
    sources = {row["source"].split("/")[-1].split(".rf.")[0] for row in rows}
    if len(sources) != len(paths) or len({hashlib.sha256(p.read_bytes()).digest() for p in paths}) != len(paths):
        raise ValueError("Duplicate source or crop")
    y = np.array([r["label"] for r in rows])
    train_mask = np.array([r["split"] == "train" for r in rows])
    test_mask = ~train_mask
    for label in LABELS:
        print(label, 'train', sum(y[train_mask] == label), 'test', sum(y[test_mask] == label))
    for name, x, clf in [
        ("Original edge features", np.array([features(p) for p in paths]), SVC(class_weight="balanced")),
        ("ResNet-18", embed(paths), make_pipeline(Normalizer(), SVC(kernel="linear", C=1))),
    ]:
        clf.fit(x[train_mask], y[train_mask])
        pred = clf.predict(x[test_mask])
        print(name, classification_report(y[test_mask], pred, labels=LABELS, zero_division=0))
        print(confusion_matrix(y[test_mask], pred, labels=LABELS))
    joblib.dump(clf, MODEL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "predict"])
    parser.add_argument("face", nargs="?")
    args = parser.parse_args()
    if args.action == "train":
        train()
    elif args.face:
        print(joblib.load(MODEL).predict(embed([args.face]))[0])
    else:
        parser.error("Supply one cropped face photo.")
