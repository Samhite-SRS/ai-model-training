FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp \
    EYEWEAR_CONTAINER=1 EYEWEAR_PORT=8766
WORKDIR /app
COPY requirements*.txt ./
RUN pip install --no-cache-dir --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu $(grep -E '^torch' requirements-transfer.txt) \
 && pip install --no-cache-dir --only-binary=:all: -r requirements-camera.txt \
 && pip check
COPY images/weights/face.onnx images/weights/resnet18-f37072fd.pth images/weights/
COPY camera.html camera.py kaggle_model.py best_safety_glasses_model*.pth checks.py glasses.py eyewear.py transfer.py scenario_notes.txt NEGATIVE_TESTS.md eyewear_three.joblib eyewear_calibration.joblib ./
USER 10001:10001
EXPOSE 8766
HEALTHCHECK --interval=15s --timeout=5s --start-period=45s --retries=3 CMD ["python","-c","import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['EYEWEAR_PORT']+'/',timeout=3).close()"]
CMD ["python","camera.py"]
