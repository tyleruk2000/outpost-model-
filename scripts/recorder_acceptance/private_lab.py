"""Start an ordinary ephemeral Model lab process with the acceptance-only helper selection."""
import json
import os
import socket
import sys
from pathlib import Path

import uvicorn

from modellab.app import create_app
from modellab.config import Network
from .assets import AcceptanceRuntime


if __name__ == "__main__":
    evidence = Path(sys.argv[1])
    with socket.socket(fileno=int(sys.argv[2])) as listener:
        if listener.getsockname()[0] != "127.0.0.1" or listener.getsockname()[1] == 8321:
            raise ValueError("The acceptance lab requires its own loopback socket.")
        os.environ["MODELLAB_THREADS"] = "1"
        app = create_app(evidence / "lab", network=Network(False, "127.0.0.1", ("127.0.0.1",), (), "recorder-acceptance"))
        app.state.recorder.runtime = AcceptanceRuntime(evidence, json.loads((evidence / "selection.json").read_text()))
        uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[listener])
