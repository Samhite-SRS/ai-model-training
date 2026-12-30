"""Loopback-only app for single-person eyewear demonstrations."""
import os
import logging
from kaggle_model import KaggleModel
from hashlib import sha256
import io
import json
import threading
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from time import perf_counter

import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps

from checks import run_checks
from eyewear import ROOT, MODEL, CALIBRATOR, describe, encoder

CONTAINER = os.getenv('EYEWEAR_CONTAINER') == '1'
PORT = int(os.getenv('EYEWEAR_PORT', '8765'))
HOST = f'127.0.0.1:{PORT}'
BIND = '0.0.0.0' if CONTAINER else '127.0.0.1'
LIMIT = 8 * 1024 * 1024
LOCK = threading.Lock()
KAGGLE_PATH = ROOT / 'best_safety_glasses_model.pth'
SAMPLES = {
    '/sample/safety': 'images/face_transfer/test/safety_glasses/24.png',
    '/sample/regular': 'images/regular/test/202.jpg',
    '/sample/none': 'images/face_transfer/test/no_eyewear/188.png',
    '/sample/challenge': 'images/face_transfer/test/no_eyewear/89.png',
    '/sample/product': 'images/test/safety_glasses/photo_2.jpg',
}


def review(reason):
    return {'label': 'review', 'reason': reason}


def decode(raw):
    if not 0 < len(raw) <= LIMIT:
        raise ValueError('Choose a photo up to 8 MB.')
    with Image.open(io.BytesIO(raw), formats=['JPEG', 'PNG', 'WEBP']) as im:
        if im.width * im.height > 16000000 or max(im.size) > 8192 or getattr(im, 'is_animated', False):
            raise ValueError('Choose a still image up to 16 megapixels.')
        return ImageOps.exif_transpose(im).convert('RGB')


class Analyzer:
    def __init__(self):
        self.net = encoder()
        self.kaggle = None
        self.kaggle_error = 'Kaggle weights missing. Add best_safety_glasses_model.pth and rebuild Docker or restart Python.'
        path = KAGGLE_PATH
        if path.is_file():
            try:
                self.kaggle = KaggleModel(path)
            except Exception:
                logging.exception('Cannot initialize Kaggle model')
                self.kaggle_error = 'Check the Kaggle checkpoint format and restart.'
        self.model = joblib.load(MODEL)
        digest, self.calibration = joblib.load(CALIBRATOR)
        if digest != sha256(MODEL.read_bytes()).hexdigest():
            raise ValueError("Calibration and classifier differ. Run python eyewear.py.")
        self.detector = cv2.FaceDetectorYN.create(str(ROOT / 'images/weights/face.onnx'), '', (640,640), .78)

    def analyze(self, image):
        image.thumbnail((960, 960))
        w,h = image.size
        if min(w,h) < 60:
            return review('Image too small. Move closer.')
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if gray.mean() < 28 or gray.mean() > 238:
            return review('Check lighting. Avoid dark scenes or glare.')
        self.detector.setInputSize((w,h))
        faces = self.detector.detect(bgr)[1]
        if faces is None or len(faces)==0:
            return review('No clear face. Use a photo of someone wearing the glasses, facing forward.')
        if len(faces)>1:
            return review('Multiple faces. Show one person at a time.')
        x,y,a,b,ex,ey,fx,fy,nx,ny,*_ = faces[0]
        if a<56 or b<60:
            return review('Face too small. Move closer.')
        if x < -.08*a or y < -.15*b or x+a>w+.08*a or y+b>h+.15*b:
            return review('Center your entire face.')
        if abs(fy-ey)>.20*a or abs(nx-(ex+fx)/2)>.18*a or abs(fx-ex)<.24*a:
            return review('Face forward and keep both eyes visible.')
        box = [max(0,int(x-.14*a)),max(0,int(y-.12*b)),min(w,int(x+1.14*a)),min(h,int(y+1.08*b))]
        l,t,r,d=box
        face=gray[t:d,l:r]
        if not 40 < face.mean() < 225 or face.std()<16:
            return review('Improve lighting on the face.')
        if cv2.Laplacian(cv2.resize(face,(128,128)),cv2.CV_64F).var()<45:
            return review('Face looks blurry. Hold still and refocus.')
        crop = image.crop(box)
        vector=describe(self.net,[crop])
        label=self.model.predict(vector)[0]
        margins=self.model.decision_function(vector)[0]
        pairs=combinations(self.model.classes_,2)
        wins=[score if label==i else -score for (i,j),score in zip(pairs,margins) if label in (i,j)]
        result = {'label': str(label), 'reason': {
            'regular_glasses': 'The frames look like everyday eyewear.',
            'no_eyewear': 'The model did not recognize glasses on this face.',
            'safety_glasses': 'The eyewear resembles protective glasses. Verify markings and fit in person.'
        }[label]}
        if min(wins) < .3:
            result = review('Uncertain eyewear. Check manually or try another angle.')
        else:
            probabilities = self.calibration.predict_proba(margins.reshape(1, -1))[0]
            # Report the displayed class, even if probability ranking differs.
            result['probabilities'] = {
                str(name): float(value)
                for name, value in zip(self.calibration.classes_, probabilities)
            }
            result['confidence'] = result['probabilities'][str(label)]
        if self.kaggle is None:
            result['kaggle'] = {'label': 'error', 'reason': self.kaggle_error}
        else:
            try:
                result['kaggle'] = self.kaggle.predict(crop)
            except Exception:
                logging.exception('Kaggle inference failed')
                result['kaggle'] = {'label': 'error', 'reason': 'Kaggle prediction unavailable.'}
        result.update(box=[l/w, t/h, (r-l)/w, (d-t)/h], margin=round(float(min(wins)), 3))
        return result


def scenario_guide():
    rows = []
    notes = (ROOT/'scenario_notes.txt').read_text().splitlines()
    for line in (ROOT/'NEGATIVE_TESTS.md').read_text().splitlines():
        if line.startswith('## '):
            group = line[3:]
        match = re.fullmatch(r'- \[ \] \*\*(NS-\d+) (.+?)\*\* \((.+?)\) — (.+)', line)
        if match:
            code, name, kind, goal = match.groups()
            rows.append(dict(code=code, group=group, name=name, kind=kind,
                             goal=goal, note=notes[int(code[3:])-1]))
    if len(rows) != len(notes) or len(rows) != 70:
        raise ValueError('Incomplete scenario guide')
    return rows


class Handler(BaseHTTPRequestHandler):
    def send_body(self, data, mime, code=200):
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Permissions-Policy','camera=(self), microphone=()')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get('Host') == HOST and self.path == '/guide':
            return self.send_body(json.dumps(scenario_guide()).encode(), 'application/json')
        if self.headers.get('Host') == HOST and self.path in SAMPLES:
            photo = ROOT / SAMPLES[self.path]
            if not photo.is_file():
                return self.send_error(404)
            return self.send_body(photo.read_bytes(), 'image/png' if photo.suffix == '.png' else 'image/jpeg')
        if self.headers.get('Host')!=HOST or self.path!='/':
            return self.send_error(404)
        self.send_body((ROOT/'camera.html').read_bytes(),'text/html; charset=utf-8')

    def do_POST(self):
        if self.path not in ('/analyze','/checks') or self.headers.get('Host')!=HOST or self.headers.get('Origin')!='http://'+HOST:
            return self.send_error(403)
        n = self.headers.get('Content-Length','0')
        if self.path == '/checks' and CONTAINER:
            return self.send_error(404, 'Test photos are excluded from this image')
        if self.path == '/checks':
            with LOCK:
                result = run_checks(self.inspect)
        elif not n.isdigit() or len(n)>9 or not 0<int(n)<=LIMIT:
            result=review('Choose a photo up to 8 MB.')
        else:
            raw=self.rfile.read(int(n))
            with LOCK:
                result=self.inspect(raw)
        self.send_body(json.dumps(result).encode(),'application/json')

    def inspect(self, raw):
        try:
            start = perf_counter()
            result = self.server.engine.analyze(decode(raw))
            result['ms'] = round((perf_counter() - start) * 1000)
            return result
        except (ValueError,OSError,SyntaxError,Image.DecompressionBombError):
            return review('Invalid photo. Use a still JPG, PNG or WebP up to 8 MB and 16 MP.')
        except Exception:
            return {'label':'error','reason':'Analysis unavailable. Restart the app.'}

    def log_message(self,*args):
        pass


if __name__=='__main__':
    engine=Analyzer()
    with ThreadingHTTPServer((BIND, PORT),Handler) as server:
        server.engine=engine
        print('Open http://'+HOST,flush=True)
        server.serve_forever()
