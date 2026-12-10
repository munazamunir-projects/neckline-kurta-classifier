"""Neckline detector + neckline-type CNN, run with ONNX Runtime (no PyTorch needed)."""
import json
import numpy as np
import onnxruntime as ort
from PIL import Image

DISPLAY = {"Mandarin Collar": "Mandarin/Band Collar"}


class NecklineModel:
    def __init__(self, folder="models"):
        with open(f"{folder}/config.json") as f:
            cfg = json.load(f)
        self.names = cfg["class_names"]
        self.det_size = int(cfg["det_imgsz"])
        self.cls_size = int(cfg["cls_imgsz"])
        cpu = ["CPUExecutionProvider"]
        self.det = ort.InferenceSession(f"{folder}/neckline_detector.onnx", providers=cpu)
        self.cls = ort.InferenceSession(f"{folder}/neckline_type_cls.onnx", providers=cpu)

    @staticmethod
    def _run(sess, x):
        return sess.run(None, {sess.get_inputs()[0].name: x})[0]

    def detect(self, img, conf=0.25):
        """Find the neckline. Returns the best box (x1, y1, x2, y2) or None."""
        s = self.det_size
        w, h = img.size
        r = min(s / w, s / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        left, top = int(round((s - nw) / 2 - 0.1)), int(round((s - nh) / 2 - 0.1))
        canvas = Image.new("RGB", (s, s), (114, 114, 114))      # letterbox, same as YOLO
        canvas.paste(img.resize((nw, nh), Image.BILINEAR), (left, top))
        x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self._run(self.det, x)[0]                         # (4 + classes, boxes)
        if out.shape[0] > out.shape[1]:
            out = out.T
        scores = out[4:].max(axis=0)
        i = int(scores.argmax())
        if scores[i] < conf:
            return None
        cx, cy, bw, bh = out[:4, i]
        x1 = max(0.0, (cx - bw / 2 - left) / r)
        y1 = max(0.0, (cy - bh / 2 - top) / r)
        x2 = min(float(w), (cx + bw / 2 - left) / r)
        y2 = min(float(h), (cy + bh / 2 - top) / r)
        return float(x1), float(y1), float(x2), float(y2)

    def classify(self, crop):
        """Neckline type probabilities for a crop (resize short side, centre crop)."""
        s = self.cls_size
        w, h = crop.size
        if w <= h:
            nw, nh = s, int(s * h / w)
        else:
            nw, nh = int(s * w / h), s
        crop = crop.resize((nw, nh), Image.BILINEAR)
        l, t = int(round((nw - s) / 2)), int(round((nh - s) / 2))
        crop = crop.crop((l, t, l + s, t + s))
        x = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        p = self._run(self.cls, x)[0].astype(np.float64)
        if p.min() < 0 or abs(p.sum() - 1) > 1e-3:             # make sure it is a softmax
            p = np.exp(p - p.max())
            p = p / p.sum()
        return p

    def predict(self, img):
        """Detect, crop (same 2.5x recipe as training), classify.
        Returns {'box': ..., 'scores': {name: prob}} sorted high to low, or None."""
        img = img.convert("RGB")
        box = self.detect(img)
        if box is None:
            return None
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = 2.5 * max(x2 - x1, y2 - y1)
        crop = img.crop((int(max(0, cx - side / 2)), int(max(0, cy - side / 2)),
                         int(min(img.width, cx + side / 2)), int(min(img.height, cy + side / 2))))
        p = self.classify(crop)
        scores = {DISPLAY.get(n, n): float(v) for n, v in zip(self.names, p)}
        return {"box": box, "scores": dict(sorted(scores.items(), key=lambda kv: -kv[1]))}
