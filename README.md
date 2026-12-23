# Safety glasses image classifier

Local prototype for one centered item per photo. Uses edge directions and a support vector machine. It cannot verify certification or determine if someone is wearing protection correctly.

Run from the project directory with the virtual environment active. Install dependencies with `python -m pip install -r requirements.txt`. Run `python glasses.py train` once to create the following folders.

| Label | Training | Held-out test |
|---|---|---|
| Verified safety glasses | images/train/safety_glasses | images/test/safety_glasses |
| Ordinary eyewear and other negatives | images/train/not_safety_glasses | images/test/not_safety_glasses |

Use JPG, PNG or WebP. Check product identity, omit unclear cases and goggles, include similar-looking ordinary frames, and match backgrounds across labels. Keep every view of the same product in one split. Review image permissions before use. Images and trained models stay local.

Run `python glasses.py train` again to evaluate and save glasses.joblib. Inspect false positives (ordinary glasses called safety glasses) in the first row, second column. Run `python glasses.py predict "example.jpg"` with a fresh photo. This always chooses a class, even for unfamiliar inputs.

## Visible-face transfer learning experiment

Run from the project folder with the virtual environment active. This experiment uses separate files from glasses.py and train_people.py.

    python -m pip install -r requirements-transfer.txt
    python transfer.py train
    python transfer.py predict images/face_transfer/test/safety_glasses/24.png

Local inputs are excluded from Git. The manifest in images/face_transfer records source filenames, face crop coordinates and the new 80/20 split. Photos come from https://www.kaggle.com/datasets/beyzakucuk/ppe-detection-v1 (listed MIT). The actual archive annotates goggles but lacks a no-goggles class. Face candidates were located using OpenCV YuNet and screened visually. Labels describe apparent protective eyewear versus no eyewear. Check individual photo rights before redistribution. The set does not test ordinary glasses or certify safety.

The frozen ImageNet encoder uses https://download.pytorch.org/models/resnet18-f37072fd.pth in images/weights/. The local people_transfer.joblib contains the trained classifier only. Provide one cropped face per prediction. The model always selects one of two classes.

On 40 test photos, the original edge method got 31 correct and transfer learning got 36. The experiment used a custom split with one crop per source filename stem and checks for duplicate and similar photos. The test set was inspected during development, and different photos may show the same person. Independent validation is still needed.
