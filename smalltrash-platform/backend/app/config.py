"""Backend settings, read from environment variables (see .env.example)."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://smalltrash:smalltrash@localhost:5432/smalltrash"

    mqtt_host: str = "localhost"
    mqtt_port: int = 1883
    mqtt_username: str = "backend"
    mqtt_password: str = ""
    mqtt_client_id: str = "smalltrash-backend"
    mqtt_tls: bool = False
    mqtt_ca_cert: str = ""

    # MinIO / S3. URLs are always signed for s3_endpoint (the address MinIO is reached at inside
    # the Docker network); browsers get them rewritten under s3_public_base, which the nginx
    # front-end proxies to MinIO with the signed Host header (works from any machine).
    s3_endpoint: str = "localhost:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_bucket: str = "detections"
    s3_secure: bool = False
    s3_region: str = "us-east-1"
    s3_public_base: str = "/s3"

    # Drone HTTP credentials for presigned uploads: "drone-01:token,drone-02:token"
    drone_tokens: str = ""

    camera_hfov_deg: float = 68.9          # 2*atan(6.17 mm / (2 * 4.5 mm)), same camera as the simulator
    telemetry_store_every_s: float = 2.0   # downsampling of stored telemetry (WebSocket gets every point)
    seed_demo: bool = True                 # create the Mahdia demo mission on first start
    cors_origins: str = "*"

    # accounts. The admin is created at start-up when no user has this e-mail yet (password never overwritten).
    admin_email: str = ""
    admin_password: str = ""
    admin_name: str = "Administrator"
    # optional demo customer for the jury demo / e2e test (created like the admin, role customer)
    demo_customer_email: str = ""
    demo_customer_password: str = ""
    demo_customer_name: str = "Demo customer"
    jwt_secret: str = ""                   # empty: random per process (sessions survive through the refresh cookie)
    access_token_ttl_s: int = 900          # 15 min, kept in browser memory only
    refresh_token_ttl_days: int = 14       # httpOnly cookie, rotated on every use
    cookie_secure: bool = False            # true behind HTTPS (also set automatically when X-Forwarded-Proto=https)
    login_max_failures: int = 5            # per e-mail + client IP ...
    login_window_s: int = 900              # ... in this window, then HTTP 429
    # fleet: drone MQTT accounts live in the broker's dynamic-security plugin (created live by the backend)
    scheduler_enabled: bool = True
    scheduler_interval_s: float = 5.0
    mqtt_dynsec: bool = True

    def token_map(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for pair in filter(None, (p.strip() for p in self.drone_tokens.split(","))):
            drone_id, _, token = pair.partition(":")
            if drone_id and token:
                out[drone_id] = token
        return out


@lru_cache
def get_settings() -> Settings:
    return Settings()
