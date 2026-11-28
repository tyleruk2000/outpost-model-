"""`python -m modellab`: serve the lab on 127.0.0.1, port 8321 or `PORT`."""

import sys

import uvicorn

# A backstop: if a response is still open this long after Ctrl-C, it is cut off.
GRACEFUL_SHUTDOWN_SECONDS = 3


class LabServer(uvicorn.Server):
    """Uvicorn, ending the app's live event streams as soon as it is asked to stop.

    Uvicorn waits for open responses to finish before it tells the app to shut down,
    and an event stream never finishes by itself; without this, Ctrl-C with a browser
    tab open would wait for the backstop. `config.app` must be the lab's app.
    """

    async def shutdown(self, sockets=None) -> None:
        self.config.app.state.bus.close()
        await super().shutdown(sockets=sockets)


def main() -> None:
    # Imported here, not at the top: a byte-pair tokeniser trains in a "spawn" child
    # process, which imports this module again (as `__mp_main__`), and it should not
    # have to load PyTorch and the whole web app to do so.
    from modellab.app import create_app
    from modellab.config import HOST, default_data_dir, default_port
    from modellab.errors import LabError

    try:
        port = default_port()
        app = create_app(default_data_dir())
    except LabError as error:
        # A setting that cannot be used (PORT, MODELLAB_THREADS): said plainly, no traceback.
        print(f"{error.message} {error.hint}", file=sys.stderr)
        sys.exit(2)
    config = uvicorn.Config(
        app,
        host=HOST,
        port=port,
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_SECONDS,
    )
    try:
        LabServer(config).run()
    except KeyboardInterrupt:
        # Uvicorn has already stopped cleanly; it raises Ctrl-C again on its way out,
        # which would only print a traceback.
        sys.exit(130)


if __name__ == "__main__":
    main()
