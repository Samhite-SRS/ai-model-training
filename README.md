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

## Safety Glasses Check camera and uploads

From this project directory on the prepared Mac, activate the virtual environment and start the loopback server.

    source .venv/bin/activate
    python camera.py

Open http://127.0.0.1:8765 in Chrome. Choose Webcam or Upload Image. Use one consenting person facing forward. Drop a photo in the dialog or choose Browse Files. Model Results starts expanded and can be collapsed. Stop Webcam ends capture. Clear removes the preview. The server analyzes frames in memory. Do not expose this development server to the network.

The standalone POST /checks endpoint requires local test photos and runs 15 checks on selected examples and input handling. The two difficult examples are intentional regression fixtures for observed errors. A mismatch is a failure, not a safety decision. See NEGATIVE_TESTS.md for the broader manual checklist. File checks include simulated invalid bytes. Browser permission, hardware, resource failures and operational hazards need separate testing.

### Local files and evaluation

Install requirements-camera.txt in a compatible environment if needed. The original binary experiment stays separate. The Git repository alone cannot reproduce this local run. The image folders, manifests, models and weights are excluded. Keep the ResNet weights and OpenCV YuNet face_detection_yunet_2023mar.onnx (local name images/weights/face.onnx). Use only trusted local model files.

    python eyewear.py
    python evaluate_camera.py

The first command retrains and replaces eyewear_three.joblib and eyewear_calibration.joblib. The second replays the 60 test photos through the face and quality checks. There is no automatic learning from user inputs. The model uses frozen ResNet-18 features and a linear three-class SVM. The 0.3 minimum pairwise margin is a heuristic, not a calibrated probability.

Added 80 train and 20 test examples of regular glasses, selected visually from https://www.kaggle.com/datasets/sehriyarmemmedli/facecropped-glasses-vs-noglasses-dataset (source paths in images/regular/manifest.json). Check source permissions before reuse. The original two classes each retain 80 train and 20 test images. Different sources, crop styles and possible repeated individuals can bias results. On these development photos, the direct classifier got 55/60. The full pipeline had 48 correct, 3 wrong and 9 reviews. One no-eyewear image was incorrectly labeled safety glasses. Do not use this prototype to authorize access, certify PPE or monitor compliance. Independent workplace validation and human review are required.

## Run Safety Glasses Check with Docker

A fresh clone needs the four files listed below. Obtain them from a trusted project maintainer through a private channel and put them at the indicated paths. Start Docker Desktop, then run this from the project directory:

    docker compose up --build -d --wait

Open http://127.0.0.1:8766/ on the same computer. Use this exact address because the app validates the browser host and origin. Webcam capture runs in the browser with permission. No camera device needs to be passed into Docker. Upload Image works without camera access.

    docker compose ps
    docker compose logs --tail=50 eyewear
    docker compose down

The local build requires these trusted artifacts that Git ignores:

- eyewear_three.joblib and eyewear_calibration.joblib (matching pair)
- images/weights/face.onnx
- images/weights/resnet18-f37072fd.pth

The image includes these files for inference. Keep the image private. Training photos, the local Python environment and the optional photo-based test suite are excluded. Model Results shows the current prediction and calibrated probabilities. No retraining happens at startup. Rebuild after changing the code or models. The standalone Python server still defaults to port 8765.

### Per-image confidence

Run python eyewear.py to generate the matching classifier and calibration files, then rebuild Docker. Logistic regression maps the three pairwise SVM scores to estimated probabilities using five-fold out-of-fold predictions on the 240 training crops. The image result displays the estimate for the predicted class. Model Results shows all three probabilities. Review cases have no score. The estimate is not a guarantee of correctness or safety compliance. The 60 development test images are too few to establish calibration on new people or cameras.

### Compare the original and Kaggle models

Place the private checkpoint `best_safety_glasses_model.pth` beside `camera.py`. Restart Python or run `docker compose up --build -d --wait` and open http://127.0.0.1:8766/. The checkpoint is included in the local Docker image at build time. Keep that image private. The notebook alone contains no trained weights.

Select **Compare models** and use Webcam or Upload Image. Both classifiers run on the same accepted face crop when the checkpoint is loaded. The switch changes the display without recapturing the frame. Face quality failures suppress both predictions. The original SVM can also request review separately. Disagreements require manual inspection. The Kaggle softmax score is uncalibrated and should not be ranked against the original calibrated confidence. Neither output verifies protection.

For local testing with the original sample images available, run `python -m unittest test_comparison`. The test uses temporary synthetic weights to check class order, review handling and fallback.
