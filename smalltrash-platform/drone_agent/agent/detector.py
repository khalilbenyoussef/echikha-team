"""Litter detectors.

DETECTOR=auto tries, in order:
  1. ultralytics + best.pt  (GPU when available: this is what runs on the Jetson / a dev PC with CUDA)
  2. onnxruntime + best.onnx (CPU; light, used by the Docker simulator image)
  3. ground truth: the image's own YOLO label file (dataset camera only)
A failure while running a model falls back to the ground truth for that frame.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import List

import numpy as np

from .camera import Frame

log = logging.getLogger("agent.detector")

CLASS_NAMES = ["Cardboar", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]


@dataclass
class Box:
    cls: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float   # pixel coordinates in frame.image


class GroundTruthDetector:
    name = "ground-truth"

    def __init__(self, names: List[str] = CLASS_NAMES):
        self.names = names

    def detect(self, frame: Frame) -> List[Box]:
        src = frame.source
        stem = os.path.splitext(os.path.basename(src))[0]
        label = os.path.join(os.path.dirname(os.path.dirname(src)), "labels", stem + ".txt")
        if not os.path.exists(label):
            return []
        W, H = frame.image.size
        boxes = []
        with open(label) as f:
            for line in f:
                vals = line.split()
                if len(vals) < 5:
                    continue
                c = int(float(vals[0]))
                xy = [float(v) for v in vals[1:]]
                if len(xy) == 4:  # YOLO bbox: cx cy w h
                    cx, cy, w, h = xy
                    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
                else:            # YOLO-seg polygon: x1 y1 x2 y2 ...
                    xs, ys = xy[0::2], xy[1::2]
                    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                x1, y1 = max(0.0, x1) * W, max(0.0, y1) * H
                x2, y2 = min(1.0, x2) * W, min(1.0, y2) * H
                if x2 - x1 >= 2 and y2 - y1 >= 2:
                    name = self.names[c] if 0 <= c < len(self.names) else "Other"
                    boxes.append(Box(name, 1.0, x1, y1, x2, y2))
        return boxes


class UltralyticsDetector:
    def __init__(self, model_path: str, conf: float):
        from ultralytics import YOLO  # heavy import, optional

        try:
            import torch
            self.device = 0 if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            self.device = "cpu"
        self.model = YOLO(model_path)
        self.conf = conf
        self.names = self.model.names
        self.name = "ultralytics {} ({})".format(os.path.basename(model_path),
                                                 "cuda" if self.device == 0 else "cpu")
        self.detect_np(np.zeros((640, 640, 3), np.uint8))  # warm-up

    def detect_np(self, rgb: np.ndarray):
        return self.model.predict(rgb[:, :, ::-1], conf=self.conf, verbose=False, device=self.device)[0]

    def detect(self, frame: Frame) -> List[Box]:
        r = self.detect_np(np.asarray(frame.image))
        out = []
        for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                          r.boxes.cls.cpu().numpy()):
            out.append(Box(self.names[int(k)], float(c), float(x1), float(y1), float(x2), float(y2)))
        return out


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> List[int]:
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ov = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][ov <= iou]
    return keep


class OnnxDetector:
    """YOLO26 ONNX export (1x(4+nc)x8400 raw head, NMS done here; or 1x300x6 end-to-end)."""

    def __init__(self, onnx_path: str, conf: float, iou: float = 0.5, names: List[str] = CLASS_NAMES):
        import onnxruntime as ort

        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(onnx_path, providers=providers)
        self.inp = self.sess.get_inputs()[0]
        shape = self.inp.shape
        self.size = int(shape[2]) if isinstance(shape[2], int) else 640
        self.conf, self.iou, self.names = conf, iou, names
        self.name = "onnxruntime {} ({})".format(os.path.basename(onnx_path), providers[0])

    def detect(self, frame: Frame) -> List[Box]:
        img = frame.image
        W, H = img.size
        r = self.size / max(W, H)
        resized = img.resize((max(1, round(W * r)), max(1, round(H * r))))
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[:resized.height, :resized.width] = np.asarray(resized)
        x = (canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        out = self.sess.run(None, {self.inp.name: x})[0]
        boxes: List[Box] = []
        if out.ndim == 3 and out.shape[-1] == 6:          # end-to-end: x1 y1 x2 y2 conf cls
            for x1, y1, x2, y2, c, k in out[0]:
                if c >= self.conf:
                    boxes.append(Box(self.names[int(k)], float(c), x1 / r, y1 / r, x2 / r, y2 / r))
            return boxes
        pred = out[0].T                                   # (8400, 4 + nc)
        scores = pred[:, 4:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        m = conf >= self.conf
        if not m.any():
            return boxes
        cx, cy, w, h = pred[m, 0], pred[m, 1], pred[m, 2], pred[m, 3]
        xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        conf, cls = conf[m], cls[m]
        keep = _nms(xyxy + cls[:, None] * 4096.0, conf, self.iou)  # class-aware NMS
        for i in keep:
            x1, y1, x2, y2 = (xyxy[i] / r).tolist()
            boxes.append(Box(self.names[int(cls[i])], float(conf[i]), max(0.0, x1), max(0.0, y1),
                             min(float(W), x2), min(float(H), y2)))
        return boxes


class FallbackDetector:
    """Primary model; on a runtime error, ground truth for that frame."""

    def __init__(self, primary, fallback: GroundTruthDetector):
        self.primary, self.fallback = primary, fallback
        self.name = primary.name
        self._warned = False

    def detect(self, frame: Frame) -> List[Box]:
        try:
            return self.primary.detect(frame)
        except Exception as exc:  # noqa: BLE001
            if not self._warned:
                log.warning("%s failed (%s): ground-truth labels used for this frame", self.primary.name, exc)
                self._warned = True
            return self.fallback.detect(frame)


def model_candidates(model_path: str) -> List[str]:
    """MODEL_PATH first; a TensorRT engine (built on the Jetson) falls back to the .pt next to it."""
    out = [model_path]
    root, ext = os.path.splitext(model_path)
    if ext.lower() == ".engine":
        out.append(root + ".pt")
    return out


def build_detector(mode: str, model_path: str, onnx_path: str, conf: float):
    """auto: best.engine (TensorRT) -> best.pt (ultralytics) -> best.onnx (onnxruntime) -> ground-truth labels."""
    gt = GroundTruthDetector()
    order = {"auto": ["ultralytics", "onnx"], "ultralytics": ["ultralytics", "onnx"], "onnx": ["onnx"], "gt": []}
    for kind in order.get(mode, order["auto"]):
        paths = model_candidates(model_path) if kind == "ultralytics" else [onnx_path]
        for path in paths:
            if not os.path.exists(path):
                log.info("detector %s skipped: %s not found", kind, path)
                continue
            try:
                det = UltralyticsDetector(path, conf) if kind == "ultralytics" else OnnxDetector(path, conf)
            except Exception as exc:  # noqa: BLE001 - missing package / GPU / TensorRT / broken model
                log.info("detector %s %s unavailable (%s)", kind, os.path.basename(path),
                         exc.__class__.__name__ + ": " + str(exc)[:120])
                continue
            log.info("detector: %s (conf >= %.2f)", det.name, conf)
            return FallbackDetector(det, gt)
    log.warning("detector: ground-truth labels (no model runtime available)")
    return gt


def crop_jpeg(frame: Frame, box: Box, min_side: int = 160, pad: float = 0.6) -> bytes:
    """Crop around the box with context, for the operator's popup."""
    import io

    W, H = frame.image.size
    bw, bh = box.x2 - box.x1, box.y2 - box.y1
    side = max(min_side, max(bw, bh) * (1 + pad))
    cx, cy = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
    x1 = int(max(0, min(W - side, cx - side / 2)))
    y1 = int(max(0, min(H - side, cy - side / 2)))
    crop = frame.image.crop((x1, y1, int(min(W, x1 + side)), int(min(H, y1 + side))))
    buf = io.BytesIO()
    crop.save(buf, "JPEG", quality=85)
    return buf.getvalue()
