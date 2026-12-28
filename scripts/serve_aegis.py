"""Run the real Aegis service from its own environment, with the platform callback runner."""

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uvicorn  # noqa: E402

from operations.aegis_sidecar import create_sidecar  # noqa: E402

if __name__ == "__main__":
    app = create_sidecar()
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=int(os.environ.get("OPS_AEGIS_PORT", "8792")),
        log_level="warning",
        access_log=False,
    )
