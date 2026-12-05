"""Cameras. A Frame is the image actually analysed plus where it sits in the full sensor frame.

DatasetCamera (simulator): the dataset tiles are 640 px crops of 4K drone frames, so each capture
places a random real tile at a random position inside a virtual FRAME_WIDTH x FRAME_HEIGHT sensor frame.
Geo-referencing then uses the full-frame geometry (GSD of the 4K frame), so object sizes stay realistic.

OpenCVCamera (Jetson): a real camera (USB index or GStreamer pipeline for CSI); its frame is the full image.
"""
from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

from PIL import Image

log = logging.getLogger("agent.camera")

IMG_EXT = (".jpg", ".jpeg", ".png")


@dataclass
class Frame:
    image: Image.Image          # RGB image fed to the detector
    source: str                 # file path / device, used for the ground-truth fallback
    offset_px: Tuple[int, int]  # top-left of `image` inside the full sensor frame
    frame_w: int
    frame_h: int


class DatasetCamera:
    def __init__(self, dataset_dir: str, frame_w: int, frame_h: int, seed: int = 0):
        img_dir = os.path.join(dataset_dir, "images")
        if not os.path.isdir(img_dir):
            img_dir = dataset_dir
        self.images: List[str] = sorted(os.path.join(img_dir, f) for f in os.listdir(img_dir)
                                        if f.lower().endswith(IMG_EXT))
        if not self.images:
            raise FileNotFoundError("no images in {}".format(img_dir))
        self.frame_w, self.frame_h = frame_w, frame_h
        self.rng = random.Random(seed)
        log.info("dataset camera: %d real drone images from %s", len(self.images), img_dir)

    def reseed(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def capture(self) -> Frame:
        path = self.rng.choice(self.images)
        img = Image.open(path).convert("RGB")
        w, h = img.size
        ox = self.rng.randint(0, max(0, self.frame_w - w))
        oy = self.rng.randint(0, max(0, self.frame_h - h))
        return Frame(img, path, (ox, oy), max(self.frame_w, w), max(self.frame_h, h))


class OpenCVCamera:
    """Real camera on the Jetson: a USB webcam (CAMERA_SOURCE=/dev/video0 or 0, V4L2, MJPG 1280x720) or a CSI camera
    through a GStreamer pipeline ('nvarguscamerasrc ! ... ! appsink').

    A background thread keeps grabbing so capture() returns the newest frame, not one that waited in the driver's
    queue while the agent was walking (captures are only every few metres / seconds).
    """

    def __init__(self, source: str, width: int = 1280, height: int = 720):
        import threading

        import cv2  # only needed on the drone

        self._cv2 = cv2
        src = int(source) if source.isdigit() else source
        if isinstance(src, str) and "!" in src:
            api = cv2.CAP_GSTREAMER
        elif isinstance(src, int) or src.startswith("/dev/video"):
            api = cv2.CAP_V4L2 if hasattr(cv2, "CAP_V4L2") else cv2.CAP_ANY
        else:
            api = cv2.CAP_ANY
        self.cap = cv2.VideoCapture(src, api)
        if not self.cap.isOpened() and api != cv2.CAP_ANY:
            self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError("cannot open camera {}".format(source))
        if api != cv2.CAP_GSTREAMER:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # 720p at 30 fps over USB 2
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        log.info("camera %s opened: %dx%d", source, int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                 int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self._lock = threading.Lock()
        self._latest = None
        self._running = True
        threading.Thread(target=self._grab_loop, name="camera", daemon=True).start()

    def _grab_loop(self) -> None:
        import time

        while self._running:
            ok, bgr = self.cap.read()
            if ok:
                with self._lock:
                    self._latest = bgr
            else:
                time.sleep(0.05)

    def reseed(self, seed: int) -> None:
        pass

    def capture(self) -> Optional[Frame]:
        with self._lock:
            bgr = self._latest
        if bgr is None:
            return None
        rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        return Frame(img, "camera", (0, 0), img.width, img.height)
