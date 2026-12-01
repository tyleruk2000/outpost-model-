"""Start the local MLflow browser interface for an existing lesson store."""

import argparse
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

from local_store import HOST, LessonError, LocalStore, absolute_folder, port_number


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


def _finish_group(pid):
    """Stop any child left behind if the MLflow launcher exited unexpectedly."""
    with suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGTERM)
        until = time.monotonic() + 3
        while time.monotonic() < until:
            os.killpg(pid, 0)
            time.sleep(0.05)
        os.killpg(pid, signal.SIGKILL)


def serve(store, port):
    """Hold the store open for one explicit loopback viewer and reap its launcher."""
    environment = store.clean_environment()
    location = f"{HOST}:{port}"
    entrypoint = Path(__file__).with_name("server_entry.py").resolve()
    command = [
        sys.executable, "-E", "-s", str(entrypoint), str(store.folder), str(port),
    ]
    print(f"Starting MLflow at http://{location}. Ctrl-C stops it.", flush=True)
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        with subprocess.Popen(command, cwd=store.folder, env=environment, start_new_session=True) as server:
            try:
                return server.wait()
            except KeyboardInterrupt:
                # Uvicorn finishes its local requests before it exits.
                with suppress(ProcessLookupError):
                    server.terminate()
                try:
                    server.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(server.pid, signal.SIGKILL)
                    server.wait()
                return 130
            finally:
                _finish_group(server.pid)
    finally:
        signal.signal(signal.SIGTERM, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, help="Absolute path of the lesson tracking folder.")
    parser.add_argument("--port", required=True, type=port_number, help="Unused local port for the MLflow viewer.")
    args = parser.parse_args()
    try:
        store = LocalStore(absolute_folder(args.store))
        with store.lease():
            return serve(store, args.port)
    except LessonError as error:
        print(error, file=sys.stderr)
        return 2
    except OSError:
        print("Could not start local MLflow. Check the tracking folder and the lesson setup.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
