"""MinIO (S3) helpers: bucket bootstrap and presigned URLs.

Every URL is signed for settings.s3_endpoint, the address MinIO has inside the Docker network
(for example minio:9000). There are two ways to reach it:
  * `url`  - absolute URL on that endpoint (containers such as drone-sim upload here directly)
  * `path` - "/<bucket>/<key>?X-Amz-..." (prefix it with any proxy that forwards to MinIO with the
             signed Host header: the nginx front-end does this under /s3, so a browser on any
             machine, or a Jetson on the LAN, can use http://<server>:8080/s3<path>)
"""
from __future__ import annotations

import logging
import time
from datetime import timedelta
from functools import lru_cache
from urllib.parse import urlsplit

from minio import Minio

from .config import get_settings

log = logging.getLogger(__name__)


class Storage:
    def __init__(self) -> None:
        s = get_settings()
        self.bucket = s.s3_bucket
        self.public_base = s.s3_public_base.rstrip("/")
        # region is set explicitly so presigning never needs a network round-trip
        self.client = Minio(s.s3_endpoint, access_key=s.s3_access_key, secret_key=s.s3_secret_key,
                            secure=s.s3_secure, region=s.s3_region)

    def ensure_bucket(self, retries: int = 30) -> None:
        for attempt in range(retries):
            try:
                if not self.client.bucket_exists(self.bucket):
                    self.client.make_bucket(self.bucket)
                    log.info("created bucket %s", self.bucket)
                return
            except Exception as exc:  # noqa: BLE001
                if attempt == retries - 1:
                    raise
                log.warning("MinIO not ready (%s), retrying...", exc.__class__.__name__)
                time.sleep(2)

    def ping(self) -> bool:
        try:
            return self.client.bucket_exists(self.bucket)
        except Exception:  # noqa: BLE001
            return False

    def _split(self, url: str) -> dict:
        parts = urlsplit(url)
        path = parts.path + ("?" + parts.query if parts.query else "")
        return {"url": url, "path": path, "public_url": f"{self.public_base}{path}"}

    def presign_put(self, key: str, expires_s: int = 900) -> dict:
        url = self.client.presigned_put_object(self.bucket, key, expires=timedelta(seconds=expires_s))
        return {"key": key, "method": "PUT", "expires_in": expires_s, **self._split(url)}

    def presign_get(self, key: str, expires_s: int = 3600) -> dict:
        url = self.client.presigned_get_object(self.bucket, key, expires=timedelta(seconds=expires_s))
        return {"key": key, "method": "GET", "expires_in": expires_s, **self._split(url)}


@lru_cache
def get_storage() -> Storage:
    return Storage()
