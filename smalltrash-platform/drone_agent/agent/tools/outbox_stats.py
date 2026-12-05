"""Print the on-board outbox state as JSON (used by the end-to-end test).

    python -m agent.tools.outbox_stats [mission_id]
"""
from __future__ import annotations

import json
import os
import sys

from ..outbox import Outbox


def main() -> None:
    data_dir = os.getenv("DATA_DIR", "./agent_data")
    ob = Outbox(os.path.join(data_dir, "agent.db"))
    mission_id = sys.argv[1] if len(sys.argv) > 1 else None
    out = {"stats": ob.stats(mission_id)}
    if mission_id:
        out["detection_seqs"] = ob.detection_seqs(mission_id)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
