"""Fetching one web address, defensively.

Fetching happens only because the person asked for that address in a new dataset. It
is defensive, because a pasted address must not become a way to read this machine or
the home network:

- http and https only, and never from https down to http on a redirect;
- the name is looked up and every address it gives must be a public one (not loopback,
  private, link-local, site-local or otherwise reserved; an IPv6 address must be global
  unicast, and one that carries an IPv4 address, as NAT64 and 6to4 do, is judged by that
  IPv4 address), and the connection goes to the address that was checked, so a second
  lookup cannot swap in another;
- each redirect (at most 5) is checked the same way;
- the size limit is counted as the bytes arrive, whatever the server says the length is;
- time: the first byte of the file must arrive within 30 seconds of starting (the name
  lookup, connecting, redirects and headers included); after that the download must keep
  up at least 50 kB a second averaged over any 20 seconds; and the whole fetch may take
  at most 10 minutes. A watchdog thread enforces these, and a stop, by shutting the
  connection down, so a server that sends its headers or chunk sizes a byte at a time
  cannot hold the fetch past them.

Proxy settings are not used, so the checked address is the one connected to.
"""

import http.client
import ipaddress
import re
import socket
import ssl
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import quote, urljoin, urlsplit

from modellab.datasets.extract import Kind, Unreadable, extract, kind_for_name
from modellab.datasets.sources import MAX_BYTES
from modellab.errors import LabError

FIRST_BYTE_SECONDS = 30.0  # from the start to the first byte of the file
MIN_BYTES_PER_SECOND = 50_000  # the slowest a download may go, averaged over...
SPEED_WINDOW_SECONDS = 20.0  # ...any this many seconds
LONGEST_SECONDS = 600.0  # the most a whole fetch may take
MAX_REDIRECTS = 5
CHUNK = 64 * 1024  # bytes read from a connection at a time
_WATCH_SECONDS = 0.05  # how often the watchdog looks

TIME_HINT = (
    "A download must start within 30 seconds, keep up at least 50 kB a second and finish "
    "within 10 minutes. Try again later, or download the file yourself and upload it."
)

# Tests only. The fetch tests serve pages from this machine (127.0.0.1), which the
# address check refuses; they add their fixture server's (address, port) here. Nothing
# else sets it: it is not read from a request, a setting or the environment.
ALLOWED_PRIVATE_ENDPOINTS: set[tuple[str, int]] = set()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------- fetching a web address


@dataclass
class Fetched:
    """What one fetch brought back, and where from."""

    url: str  # the address asked for
    final_url: str  # where it ended up, after redirects
    fetched_at: str
    content_type: str  # e.g. "text/html"
    charset: str | None
    data: bytes


class FetchStopped(Exception):
    """A fetch given up because the lab is stopping."""


ERROR_BODY_BYTES = 4096  # the most of a non-200 answer's body that is kept


class ServerAnswered(LabError):
    """`fetch_failed` for a server that answered, but not with the file: `answered` is
    its status (404, say), for callers that treat some answers as news, not failure;
    `body` the start of what it sent (at most `ERROR_BODY_BYTES`), and `retry_after` its
    Retry-After header, if any."""

    def __init__(self, answered: int, error: LabError, body: bytes = b"", retry_after: str | None = None) -> None:
        super().__init__(error.code, error.message, error.hint, error.status)
        self.answered = answered
        self.body = body
        self.retry_after = retry_after


_REDIRECTS = {301, 302, 303, 307, 308}


def _fetch_failed(url: str, reason: str, hint: str | None = None) -> LabError:
    return LabError(
        "fetch_failed",
        f"Could not fetch {url}: {reason}.",
        hint or "Check the address in a browser; if it works there, try again later.",
    )


_GLOBAL_UNICAST = ipaddress.ip_network("2000::/3")
_IPV4_COMPATIBLE = ipaddress.ip_network("::/96")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
# Local-use NAT64 (RFC 8215): the IPv4 address may sit anywhere in it, and it leads into
# a network of the operator's own, so the whole range is refused.
_LOCAL_NAT64 = ipaddress.ip_network("64:ff9b:1::/48")


def _is_public(address: str) -> bool:
    """True for an address on the public internet; False for loopback, private,
    link-local, site-local, shared, multicast, reserved and unspecified ones.

    An IPv6 address that carries an IPv4 address (IPv4-mapped `::ffff:a.b.c.d`,
    IPv4-compatible `::a.b.c.d`, NAT64 `64:ff9b::a.b.c.d`, 6to4 `2002:aabb:ccdd::`) is
    judged by that IPv4 address, since that is where it leads; local-use NAT64
    (`64:ff9b:1::/48`) is refused; any other IPv6 address must be global unicast
    (`2000::/3`).
    """
    ip = ipaddress.ip_address(address.split("%", 1)[0])  # drop an IPv6 zone ("fe80::1%eth0")
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_public(str(ip.ipv4_mapped))
        if ip in _LOCAL_NAT64:
            return False
        if ip in _IPV4_COMPATIBLE or ip in _NAT64:
            return _is_public(str(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)))  # the last 32 bits
        if ip.sixtofour is not None:
            return _is_public(str(ip.sixtofour))
        return ip in _GLOBAL_UNICAST and ip.is_global
    return ip.is_global and not ip.is_multicast


@dataclass
class _Target:
    """An address checked and ready to connect to."""

    scheme: str
    host: str
    port: int
    path: str  # with its query, as it goes on the request line
    addresses: list[str]  # what `host` resolved to, every one checked


def _lookup(host: str, port: int) -> list[str]:
    """Every address `host` has, in the order the system gives them."""
    found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(entry[4][0] for entry in found))


def check_url(
    url: str,
    asked: str | None = None,
    resolve: bool = True,
    lookup: Callable[[str, int], list[str]] = _lookup,
) -> _Target:
    """Check that `url` may be fetched, and (with `resolve`) what to connect to.

    `asked` is the address the person gave, for messages, when `url` is a redirect.
    Without `resolve` only what the address itself says is checked (its form, and an
    address written as numbers): quick, for refusing a bad address before any work.
    `lookup` finds a name's addresses (`fetch` passes one that keeps to its deadline).
    """
    asked = asked or url
    via = "" if url == asked else f"it redirected to {url}, and "
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        raise _fetch_failed(asked, f"{via}that is not a web address", "Give an address starting with http:// or https://.") from None
    if parts.scheme not in ("http", "https"):
        raise _fetch_failed(asked, f"{via}only http and https addresses can be fetched", "Give an address starting with http:// or https://.")
    if not parts.hostname:
        raise _fetch_failed(asked, f"{via}the address names no server", "Give an address such as https://example.org/page.")
    if parts.username is not None or parts.password is not None:
        raise _fetch_failed(asked, f"{via}addresses with a user name or password are not fetched", "Give the address without the part before @.")
    host = parts.hostname
    port = port or (443 if parts.scheme == "https" else 80)
    path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
    if parts.query:
        path += "?" + quote(parts.query, safe="/%:@!$&'()*+,;=-._~?")

    refused_hint = (
        "The lab fetches only from the public internet, so that a pasted address cannot be used "
        "to reach this machine or others on your network. Download the file yourself and upload it instead."
    )

    def check(address: str) -> None:
        if not _is_public(address) and (address, port) not in ALLOWED_PRIVATE_ENDPOINTS:
            raise _fetch_failed(asked, f"{via}{host} is at {address}, which is not a public internet address", refused_hint)

    try:
        literal = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        literal = None
    if literal is not None:
        check(host)
        return _Target(parts.scheme, host, port, path, [host])
    if not resolve:
        return _Target(parts.scheme, host, port, path, [])
    try:
        addresses = lookup(host, port)
    except (socket.gaierror, UnicodeError) as error:
        raise _fetch_failed(asked, f"{via}the name {host} could not be found ({error})") from None
    # Every address must pass, not just one: the connection could go to any of them.
    for address in addresses:
        check(address)
    return _Target(parts.scheme, host, port, path, addresses)


class _Watchdog:
    """Watches one fetch from its own thread, and ends it when it breaks a time rule or
    is asked to stop, by shutting its connection down.

    Blocking reads inside `http.client` (a status line, headers, a chunk size) can loop
    over many small receives in one call, and a socket timeout bounds only each receive,
    so only something outside the reading thread can hold the fetch to its time.
    """

    def __init__(self, asked: str, should_stop: Callable[[], bool] | None) -> None:
        self.asked = asked
        self.should_stop = should_stop
        self.started = time.monotonic()
        self.received = 0  # bytes of the file so far (set by the reader)
        self.first_byte_at: float | None = None
        self.samples: deque[tuple[float, int]] = deque()  # (time, received), the last window's worth
        self.reason: str | None = None  # why it was ended: "stopped", or a time rule broken
        self.lock = threading.Lock()
        self.sock: socket.socket | None = None
        self.done = threading.Event()
        threading.Thread(target=self._run, name="fetch-watchdog", daemon=True).start()

    def first_byte_left(self) -> float:
        """Seconds left for the first byte (or for a step before it), at least a little."""
        return max(0.01, self.started + FIRST_BYTE_SECONDS - time.monotonic())

    def watch(self, sock: socket.socket) -> None:
        """The connection to shut down if the fetch must end (each redirect has its own)."""
        with self.lock:
            self.sock = sock
            if self.reason is not None:
                self._shut()

    def arrived(self, received: int) -> None:
        """The reader has `received` bytes of the file in all."""
        if self.first_byte_at is None:
            self.first_byte_at = time.monotonic()
        self.received = received

    def _verdict(self, now: float) -> str | None:
        if self.should_stop is not None and self.should_stop():
            return "stopped"
        if now - self.started > LONGEST_SECONDS:
            return f"it took longer than {LONGEST_SECONDS / 60:g} minutes, the most a download may take"
        if self.first_byte_at is None:
            if now - self.started > FIRST_BYTE_SECONDS:
                return f"nothing of the file arrived within {FIRST_BYTE_SECONDS:g} seconds"
            return None
        self.samples.append((now, self.received))
        # Keep the newest sample at least a window old, and every one after it.
        while len(self.samples) > 1 and self.samples[1][0] <= now - SPEED_WINDOW_SECONDS:
            self.samples.popleft()
        then, received_then = self.samples[0]
        if now - then >= SPEED_WINDOW_SECONDS and now - self.first_byte_at >= SPEED_WINDOW_SECONDS:
            speed = (self.received - received_then) / (now - then)
            if speed < MIN_BYTES_PER_SECOND:
                return (
                    f"it arrived at under {MIN_BYTES_PER_SECOND // 1000:g} kB a second "
                    f"over {SPEED_WINDOW_SECONDS:g} seconds"
                )
        return None

    def _run(self) -> None:
        while not self.done.wait(_WATCH_SECONDS):
            reason = self._verdict(time.monotonic())
            if reason is not None:
                with self.lock:
                    self.reason = reason
                    self._shut()
                return

    def _shut(self) -> None:
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)  # any read blocked on it returns at once
            except OSError:
                pass

    def lookup(self, host: str, port: int) -> list[str]:
        """`_lookup`, given up on once the first byte is due or the fetch must end:
        the system's name lookup has no timeout of its own."""
        result: list = []

        def run() -> None:
            try:
                result.append(_lookup(host, port))
            except BaseException as error:  # noqa: BLE001 - raised in the fetching thread
                result.append(error)

        thread = threading.Thread(target=run, name="fetch-lookup", daemon=True)
        thread.start()
        while thread.is_alive() and self.reason is None and time.monotonic() - self.started < FIRST_BYTE_SECONDS:
            thread.join(_WATCH_SECONDS)
        if not result:
            if self.reason == "stopped":
                raise FetchStopped
            raise _fetch_failed(self.asked, f"looking up the name {host} took longer than {FIRST_BYTE_SECONDS:g} seconds", TIME_HINT)
        if isinstance(result[0], BaseException):
            raise result[0]
        return result[0]

    def end_if_ended(self) -> None:
        """Raise what ended the fetch, if the watchdog ended it."""
        if self.reason == "stopped":
            raise FetchStopped
        if self.reason is not None:
            raise _fetch_failed(self.asked, self.reason, TIME_HINT)

    def close(self) -> None:
        self.done.set()


class _PinnedConnection(http.client.HTTPConnection):
    """An HTTP(S) connection to one checked address, naming the host in its request (and,
    for https, checking the host's certificate), so no second lookup is made."""

    def __init__(self, target: _Target, address: str, watchdog: _Watchdog) -> None:
        super().__init__(target.host, target.port, timeout=watchdog.first_byte_left())
        self.address = address
        self.watchdog = watchdog
        self.tls = ssl.create_default_context() if target.scheme == "https" else None
        self.default_port = 443 if self.tls else 80  # so the Host header leaves out a default port
        # Kept here too: `http.client` lets go of `sock` once a response that ends the
        # connection arrives, but the timeout must still be set while it is read.
        self.raw: socket.socket | None = None

    def connect(self) -> None:
        self.sock = socket.create_connection((self.address, self.port), self.timeout)
        self.watchdog.watch(self.sock)
        if self.tls is not None:
            # Wrapping takes the connection over from the plain socket, so the watchdog is
            # handed the wrapped one before the handshake starts: a server that accepts
            # and then never answers the handshake can still be stopped.
            self.sock = self.tls.wrap_socket(self.sock, server_hostname=self.host, do_handshake_on_connect=False)
            self.watchdog.watch(self.sock)
            self.sock.do_handshake()
        self.raw = self.sock


def _open(target: _Target, watchdog: _Watchdog) -> tuple[_PinnedConnection, http.client.HTTPResponse]:
    """Connect to the first of the target's addresses that answers and send the request."""
    last_error: OSError | None = None
    for address in target.addresses:
        watchdog.end_if_ended()
        connection = _PinnedConnection(target, address, watchdog)
        try:
            connection.request(
                "GET",
                target.path,
                headers={
                    "User-Agent": "Model lab (a local teaching tool)",
                    "Accept": "text/html, text/plain, text/markdown, application/pdf, text/*;q=0.9, */*;q=0.5",
                    "Accept-Encoding": "identity",
                },
            )
            connection.raw.settimeout(watchdog.first_byte_left())
            return connection, connection.getresponse()
        except ssl.SSLCertVerificationError:
            connection.close()
            raise
        except OSError as error:
            connection.close()
            last_error = error
            if isinstance(error, TimeoutError) or watchdog.reason is not None:
                raise
    raise last_error or OSError("no address to connect to")


def fetch(
    url: str,
    on_progress: Callable[[int, int | None], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    max_bytes: int = MAX_BYTES,
) -> Fetched:
    """Fetch one page or file, following at most `MAX_REDIRECTS` redirects, refusing it
    once more than `max_bytes` (at most `MAX_BYTES`) has arrived.

    `on_progress(done, total)` is called as bytes arrive (`total` is None when the server
    does not say). `should_stop()` is asked about twenty times a second; once it is
    true the connection is shut and `FetchStopped` raised. Every failure is
    `LabError("fetch_failed")` naming the address and the reason; the time rules are in
    this module's docstring.
    """
    watchdog = _Watchdog(url, should_stop)
    try:
        return _fetch(url, watchdog, on_progress, min(max_bytes, MAX_BYTES))
    except (LabError, FetchStopped):
        raise  # already says what happened (each place a read can be cut short asks the watchdog)
    except Exception:
        watchdog.end_if_ended()  # a read the watchdog cut short is reported as what it was
        raise
    finally:
        watchdog.close()


def _fetch(url: str, watchdog: _Watchdog, on_progress, max_bytes: int) -> Fetched:
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        target = check_url(current, asked=url, lookup=watchdog.lookup)
        try:
            connection, response = _open(target, watchdog)
        except LabError:
            raise
        except TimeoutError:
            watchdog.end_if_ended()
            raise _fetch_failed(url, f"nothing of the file arrived within {FIRST_BYTE_SECONDS:g} seconds", TIME_HINT) from None
        except ssl.SSLCertVerificationError as error:
            raise _fetch_failed(url, f"the server's certificate could not be checked ({error.verify_message})") from None
        except ssl.SSLError as error:
            watchdog.end_if_ended()
            raise _fetch_failed(url, f"the secure connection failed ({error.reason or error})") from None
        except http.client.HTTPException as error:
            watchdog.end_if_ended()
            raise _fetch_failed(url, f"the server's answer was not valid HTTP ({type(error).__name__})") from None
        except OSError as error:
            watchdog.end_if_ended()
            raise _fetch_failed(url, f"could not connect to {target.host} ({error.strerror or error})") from None
        try:
            if response.status in _REDIRECTS:
                location = response.getheader("Location")
                if not location:
                    raise _fetch_failed(url, f"the server answered {response.status} but said nowhere to go")
                following = urljoin(current, location.strip())
                if urlsplit(current).scheme == "https" and urlsplit(following).scheme == "http":
                    raise _fetch_failed(
                        url,
                        f"it redirected from https to {following}, which is not private (http)",
                        "Give the http address yourself if you mean to fetch it without https.",
                    )
                current = following
                continue
            if response.status != 200:
                raise ServerAnswered(
                    response.status,
                    _fetch_failed(url, f"the server answered {response.status} {response.reason}".rstrip()),
                    _read_some(connection, response, watchdog),
                    response.getheader("Retry-After"),
                )
            encoding = (response.getheader("Content-Encoding") or "identity").strip().lower()
            if encoding != "identity":
                raise _fetch_failed(url, f"the server sent it compressed ({encoding}), which the lab does not unpack")
            media_type, _, parameters = (response.getheader("Content-Type") or "").partition(";")
            charset = re.search(r"charset\s*=\s*\"?([\w.:-]+)", parameters, re.IGNORECASE)
            data = _read_capped(connection, response, watchdog, url, on_progress, max_bytes)
            return Fetched(
                url=url,
                final_url=current,
                fetched_at=_now(),
                content_type=media_type.strip().lower(),
                charset=charset.group(1).lower() if charset else None,
                data=data,
            )
        except TimeoutError:
            watchdog.end_if_ended()
            raise _fetch_failed(url, "the server stopped sending", TIME_HINT) from None
        except (http.client.HTTPException, OSError) as error:
            watchdog.end_if_ended()
            raise _fetch_failed(url, f"the connection broke while reading ({type(error).__name__})") from None
        finally:
            connection.close()
    raise _fetch_failed(url, f"it redirected more than {MAX_REDIRECTS} times")


def _read_some(connection, response, watchdog: _Watchdog) -> bytes:
    """The start of a non-200 answer's body (at most `ERROR_BODY_BYTES`), for the reason it
    may give; b"" if it cannot be read. The watchdog's rules still hold the read."""
    received = bytearray()
    try:
        while len(received) < ERROR_BODY_BYTES and not response.isclosed() and watchdog.reason is None:
            connection.raw.settimeout(watchdog.first_byte_left())
            chunk = response.read1(ERROR_BODY_BYTES - len(received))
            if not chunk:
                break
            received += chunk
    except (OSError, http.client.HTTPException):
        pass
    return bytes(received)


def _read_capped(connection, response, watchdog: _Watchdog, asked: str, on_progress, max_bytes: int = MAX_BYTES) -> bytes:
    """The response body, read a chunk at a time and refused once it passes `max_bytes`.

    The server's Content-Length is used to refuse early and to show progress, never to
    decide how much to accept: the count of bytes that actually arrived decides.
    """
    total = response.length  # None when the server does not say
    too_large = f"it is larger than the limit of {max_bytes / 1_000_000:g} MB"
    if total is not None and total > max_bytes:
        raise _fetch_failed(asked, too_large, "Download a smaller file, or split it and upload the parts.")
    received = bytearray()
    while True:
        watchdog.end_if_ended()
        if response.isclosed():
            break  # all of it has arrived (and `http.client` closed the socket)
        # A backstop only: the watchdog holds the fetch to its rules.
        connection.raw.settimeout(LONGEST_SECONDS)
        # `read1` returns whatever has arrived (up to CHUNK), so progress is told as it comes.
        chunk = response.read1(CHUNK)
        if not chunk:
            break
        received += chunk
        watchdog.arrived(len(received))
        if len(received) > max_bytes:
            raise _fetch_failed(asked, too_large, "Download a smaller file, or split it and upload the parts.")
        if on_progress is not None:
            on_progress(len(received), total)
    # A connection the watchdog shut looks like the end of the file: it is not.
    watchdog.end_if_ended()
    return bytes(received)


def fetched_kind(fetched: Fetched) -> Kind:
    """How to read a fetched file: by the type the server gave, else by its address."""
    media = fetched.content_type
    if media in ("text/html", "application/xhtml+xml"):
        return "html"
    if media == "application/pdf":
        return "pdf"
    if media.startswith("text/"):
        return "text"
    # A server that gives no useful type: the address's extension, else the bytes.
    by_name = kind_for_name(urlsplit(fetched.final_url).path, set())
    if by_name is not None and by_name != "text":
        return by_name
    return "pdf" if fetched.data.startswith(b"%PDF-") else "text"


_META_CHARSET = re.compile(rb"<meta[^>]+charset\s*=\s*[\"']?([\w.:-]+)", re.IGNORECASE)


def fetched_encoding(fetched: Fetched) -> str:
    """The encoding to read a fetched file in: the one the server names; for a page that
    names none, the one its own `<meta charset>` names near the top; else UTF-8."""
    if fetched.charset is None and fetched_kind(fetched) == "html":
        declared = _META_CHARSET.search(fetched.data[:4096])
        if declared:
            return declared.group(1).decode("ascii").lower()
    return fetched.charset or "utf-8"


def fetched_text(fetched: Fetched) -> str:
    """The text of what was fetched; `fetch_failed` naming the reason when it is not text."""
    try:
        return extract(fetched.data, fetched_kind(fetched), fetched_encoding(fetched))
    except Unreadable as error:
        what = f" (the server called it {fetched.content_type})" if fetched.content_type else ""
        raise _fetch_failed(
            fetched.url,
            f"what came back{what} gave no text: {str(error).rstrip('.')}",
            "The lab reads plain text, Markdown, HTML and PDF. Check the address leads to one of those.",
        ) from None
