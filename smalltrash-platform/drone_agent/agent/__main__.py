"""python -m agent   (configuration via environment variables, see drone_agent/README.md)"""
from __future__ import annotations

import logging
import signal
import sys

from .config import Config
from .core import DroneAgent


def main() -> int:
    cfg = Config.from_env()
    logging.basicConfig(level=getattr(logging, cfg.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", stream=sys.stdout)
    agent = DroneAgent(cfg)

    def _term(*_):
        logging.getLogger("agent").info("shutting down")
        agent.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    agent.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
