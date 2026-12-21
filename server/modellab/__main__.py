"""`python -m modellab`: serve the lab locally or in explicitly enabled network mode."""

import ipaddress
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


def print_fleet_lines(app, network) -> None:
    """Say that fleet access is on and where the key is. The key itself is never printed:
    a lab's terminal output is kept by `docker logs`, the systemd journal and redirected
    start scripts. The person reads the file on this computer and types the key into the
    control lab."""
    import os
    import shlex

    from modellab.fleet.identity import KEY_FILE

    fleet = app.state.fleet
    path = app.state.data_dir.resolve() / KEY_FILE
    # Quoted, so a data folder with a space or a quote in its path still names one file.
    quoted = shlex.quote(str(path))
    read = f"docker exec <container> cat {quoted}" if os.environ.get("MODELLAB_CONTAINER") == "1" else f"cat {quoted}"
    print("Fleet access is on: a control lab that holds this lab's fleet key can send it runs.", flush=True)
    print(f"  {'Made a new fleet key' if fleet.created else 'The fleet key is'} in {path}", flush=True)
    print(f"  Read it with: {read}", flush=True)
    print(f"  Fleet key short id: {fleet.short_key_id}", flush=True)
    print(f"  Machine identity: {fleet.machine}", flush=True)
    if network.enabled and app.state.access is None:
        print("  Browser access is open; the fleet key protects only the machine API.", flush=True)


def main() -> None:
    # Imported here, not at the top: a byte-pair tokeniser trains in a "spawn" child
    # process, which imports this module again (as `__mp_main__`), and it should not
    # have to load PyTorch and the whole web app to do so.
    from modellab.app import create_app
    from modellab.config import default_data_dir, default_port, network_settings
    from modellab.errors import LabError
    from modellab.coding_laboratory.launcher import launch_runner

    try:
        port = default_port()
        network = network_settings()
        app = create_app(default_data_dir(preserve_leaf=network.enabled), network=network)
    except LabError as error:
        # A setting that cannot be used (PORT, MODELLAB_THREADS): said plainly, no traceback.
        print(f"{error.message} {error.hint}", file=sys.stderr)
        sys.exit(2)
    if network.enabled:
        print("Network mode. Open the lab at one of these addresses:", flush=True)
        for host in network.hosts:
            # An IPv4 wildcard cannot serve an IPv6 URL. A specific interface
            # can only serve its own literal address (and names resolving to it).
            try:
                ip = ipaddress.ip_address(host)
            except ValueError:
                ip = None
            if host == "localhost" and network.bind not in ("0.0.0.0", "::", "127.0.0.1", "::1", "localhost"):
                continue
            if ip and not (network.bind == "::" or network.bind == host or (network.bind == "0.0.0.0" and ip.version == 4)):
                continue
            name = f"[{host}]" if ":" in host else host
            print(f"  http://{name}:{port}", flush=True)
        if app.state.access is None:
            print("Access token disabled: anyone who can reach this lab can use it.", flush=True)
        elif app.state.access.created:
            print("Access token (shown once):", app.state.access.token.decode("ascii"), flush=True)
        else:
            print("Read the existing token from", app.state.data_dir / "access-token", flush=True)
    elif network.bind == "0.0.0.0":
        print("Container mode is on. Publish the port to 127.0.0.1 only on the Docker host.", flush=True)
    else:
        name = f"[{network.bind}]" if ":" in network.bind else network.bind
        print(f"Model lab: open http://{name}:{port}   (Ctrl-C stops it)", flush=True)
    if app.state.fleet is not None:
        print_fleet_lines(app, network)
    config = uvicorn.Config(
        app,
        host=network.bind,
        proxy_headers=False,
        access_log=not network.enabled,  # access logs include the complete request target
        port=port,
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_SECONDS,
    )
    if app.state.fleet is not None:
        # After uvicorn has set up its loggers: no query of a machine API request is logged.
        from modellab.fleet.peer_auth import install_access_log_filter
        install_access_log_filter()
    try:
        with launch_runner(port, network) as runner:
            app.state.coding_runner = runner
            LabServer(config).run()
    except (ValueError, RuntimeError) as error:
        print(f"Coding runner could not start: {error}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        # Uvicorn has already stopped cleanly; it raises Ctrl-C again on its way out,
        # which would only print a traceback.
        sys.exit(130)


if __name__ == "__main__":
    main()
