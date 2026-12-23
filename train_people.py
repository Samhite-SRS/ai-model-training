"""Experimental classifier for visible-face photos, not full-scene detection."""
import json
from collections import Counter

import joblib
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC

from glasses import ROOT, features

DATA = ROOT / "images" / "visible_faces"
LABELS = ["no_eyewear", "safety_glasses"]


def load_samples():
    records = json.loads((DATA / "manifest.json").read_text())
    counts = Counter((r["split"], r["label"]) for r in records)
    expected = {(split, label): n for split, n in [('train', 12), ('test', 3)]
                for label in LABELS}
    if counts != expected or len({r["file"] for r in records}) != 30:
        raise ValueError("Expected 30 unique frames with a balanced 80/20 split.")
    seen = set()
    samples = {"train": ([], []), "test": ([], [])}
    for row in records:
        split, label = row["split"], row["label"]
        path = DATA / row["file"]
        if not path.exists():
            raise FileNotFoundError(f"Missing crop: {path}")
        vector = features(path)
        if vector.tobytes() in seen:
            raise ValueError(f"Duplicate features: {path}")
        seen.add(vector.tobytes())
        samples[split][0].append(vector)
        samples[split][1].append(label)
    return samples


def main():
    samples = load_samples()
    x, y = samples["train"]
    test, truth = samples["test"]
    model = SVC(kernel="rbf", class_weight="balanced").fit(x, y)
    predicted = model.predict(test)
    print(classification_report(truth, predicted, labels=LABELS, zero_division=0))
    print("Actual rows, predicted columns:", LABELS)
    print(confusion_matrix(truth, predicted, labels=LABELS))
    joblib.dump(model, ROOT / "people_pilot.joblib")


if __name__ == "__main__":
    main()
