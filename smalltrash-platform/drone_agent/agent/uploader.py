"""Image upload via presigned URL: ask the backend (drone token), then PUT straight to MinIO/S3."""
from __future__ import annotations

import logging
import os

import requests

from .config import Config

log = logging.getLogger("agent.uploader")


class NetworkDown(ConnectionError):
    pass


class ImageUploader:
    def __init__(self, cfg: Config, link):
        self.cfg = cfg
        self.link = link
        self.session = requests.Session()

    def upload(self, path: str, key: str) -> None:
        if not self.link.network_up:
            raise NetworkDown("network down (simulated outage)")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        r = self.session.post(
            "{}/api/drones/{}/uploads".format(self.cfg.api_url.rstrip("/"), self.cfg.drone_id),
            json={"key": key, "content_type": "image/jpeg"},
            headers={"Authorization": "Bearer {}".format(self.cfg.drone_token)}, timeout=5)
        r.raise_for_status()
        presigned = r.json()
        url = presigned["url"]
        if self.cfg.s3_upload_base:  # MinIO only reachable through the front-end proxy
            url = self.cfg.s3_upload_base.rstrip("/") + presigned["path"]
        with open(path, "rb") as f:
            put = self.session.put(url, data=f.read(), headers={"Content-Type": "image/jpeg"}, timeout=10)
        put.raise_for_status()
        log.debug("uploaded %s", key)
