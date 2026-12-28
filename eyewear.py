"""Three-class experiment. Keep the original binary model unchanged."""
import json
import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import SVC
from torchvision.models import ResNet18_Weights
from transfer import DATA, ROOT, encoder

MODEL = ROOT / 'eyewear_three.joblib'
CALIBRATOR = ROOT / 'eyewear_calibration.joblib'
CLASSES = ['no_eyewear', 'regular_glasses', 'safety_glasses']
TRANSFORM = ResNet18_Weights.DEFAULT.transforms()


@torch.inference_mode()
def describe(net, images):
    batch = torch.stack([TRANSFORM(im.convert('RGB')) for im in images])
    return net(batch).numpy()


def records():
    for folder in [DATA, ROOT / 'images/regular']:
        for row in json.loads((folder / 'manifest.json').read_text()):
            yield folder / row['file'], row['label'], row['split']


def calibrate(model, x, y):
    # Each training photo gets scores from a fold that did not train on it.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = np.empty((len(y), 3))
    for fit, held in folds.split(x, y):
        fold = clone(model).fit(x[fit], y[fit])
        scores[held] = fold.decision_function(x[held])
    return LogisticRegression(max_iter=1000).fit(scores, y)


def train():
    import joblib
    from hashlib import sha256
    samples = list(records())
    paths, labels, splits = zip(*samples)
    if len({sha256(f.read_bytes()).digest() for f in paths}) != len(paths):
        raise ValueError('Duplicate image')
    net = encoder()
    x = np.concatenate([describe(net, [Image.open(f).convert('RGB') for f in paths[i:i+16]])
                        for i in range(0, len(paths), 16)])
    y = np.array(labels)
    train = np.array(splits) == 'train'
    model = make_pipeline(Normalizer(), SVC(kernel='linear', class_weight='balanced',
                                           decision_function_shape='ovo'))
    model.fit(x[train], y[train])
    predicted = model.predict(x[~train])
    print(classification_report(y[~train], predicted, labels=CLASSES, digits=3))
    print(confusion_matrix(y[~train], predicted, labels=CLASSES))
    calibration = calibrate(model, x[train], y[train])
    probabilities = calibration.predict_proba(model.decision_function(x[~train]))
    chosen = probabilities[np.arange(len(predicted)), np.searchsorted(calibration.classes_, predicted)]
    print(f"Mean estimated confidence: {chosen.mean():.1%}, observed accuracy: {(predicted == y[~train]).mean():.1%}")
    joblib.dump(model, MODEL)
    joblib.dump((sha256(MODEL.read_bytes()).hexdigest(), calibration), CALIBRATOR)


if __name__ == '__main__':
    train()
