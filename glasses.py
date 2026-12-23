"""Binary classifier for single-item photos."""
import argparse
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "glasses.joblib"
LABELS = ["not_safety_glasses", "safety_glasses"]


def features(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("L")
        image = ImageOps.pad(image, (96, 96), color=255)
        pixels = np.asarray(image, dtype=float) / 255
    # Summarize edge directions in small regions to represent shape.
    dy, dx = np.gradient(pixels)
    bins = (np.arctan2(dy, dx) % np.pi * 9 / np.pi).astype(int) % 9
    magnitude = np.hypot(dx, dy)
    cells = np.stack([
        (magnitude * (bins == i)).reshape(8, 12, 8, 12).sum(axis=(1, 3))
        for i in range(9)
    ])
    return (cells / (np.linalg.norm(cells, axis=0) + 0.01)).ravel()


def dataset(split, seen):
    rows, labels = [], []
    for label in LABELS:
        folder = ROOT / "images" / split / label
        folder.mkdir(parents=True, exist_ok=True)
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            row = features(path)
            key = row.tobytes()
            if key in seen:
                raise ValueError(f"Identical image features: {path} and {seen[key]}")
            seen[key] = path
            rows.append(row)
            labels.append(label)
    return rows, labels


def train():
    seen = {}
    x, y = dataset("train", seen)
    test, truth = dataset("test", seen)
    for split, labels in [("train", y), ("test", truth)]:
        for label in LABELS:
            print(f"images/{split}/{label}: {labels.count(label)}")
    if set(y) != set(LABELS) or set(truth) != set(LABELS):
        raise ValueError("Add labeled photos to all four folders before training.")
    model = SVC(kernel="rbf", class_weight="balanced").fit(x, y)
    predictions = model.predict(test)
    print(classification_report(truth, predictions, labels=LABELS, zero_division=0))
    print("Rows = actual, columns = predicted. Order:", LABELS)
    print(confusion_matrix(truth, predictions, labels=LABELS))
    joblib.dump(model, MODEL)
    print("Saved", MODEL.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "predict"])
    parser.add_argument("photo", nargs="?", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "train":
            train()
        elif not args.photo:
            parser.error("Provide a photo path.")
        elif not MODEL.exists():
            parser.error("Train the model first.")
        else:
            print("Prediction:", joblib.load(MODEL).predict([features(args.photo)])[0])
    except (ValueError, OSError) as error:
        parser.error(str(error))
