"""Fetching one web address, defensively.

Fetching happens only because the person asked for that address in a new dataset. It
is defensive, because a pasted address must not become a way to read this machine or
the home network: http and https only; the name is looked up and every address it gives
must be a public one (not loopback, private, link-local or otherwise reserved), and the
connection goes to the address that was checked, so a second lookup cannot swap in
another; each redirect (at most 5) is checked the same way; the size limit is counted as
the bytes arrive, whatever the server says the length is; and the whole fetch, redirects
included, has 30 seconds. Proxy settings are not used, so the checked address is the one
connected to.
"""

import http.client
import ipaddress
import re
import socket
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import quote, urljoin, urlsplit

from modellab.datasets.extract import Kind, Unreadable, extract, kind_for_name
from modellab.datasets.sources import MAX_BYTES
from modellab.errors import LabError

FETCH_TIMEOUT_SECONDS = 30.0  # for the whole fetch, redirects included
MAX_REDIRECTS = 5
CHUNK = 64 * 1024  # bytes read from a connection at a time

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


_REDIRECTS = {301, 302, 303, 307, 308}


def _fetch_failed(url: str, reason: str, hint: str | None = None) -> LabError:
    return LabError(
        "fetch_failed",
        f"Could not fetch {url}: {reason}.",
        hint or "Check the address in a browser; if it works there, try again later.",
    )


def _is_public(address: str) -> bool:
    """True for an address on the public internet; False for loopback, private,
    link-local, shared, multicast, reserved and unspecified ones."""
    ip = ipaddress.ip_address(address.split("%", 1)[0])  # drop an IPv6 zone ("fe80::1%eth0")
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped  # "::ffff:127.0.0.1" is 127.0.0.1
    return ip.is_global and not ip.is_multicast


@dataclass
class _Target:
    """An address checked and ready to connect to."""

    scheme: str
    host: str
    port: int
    path: str  # with its query, as it goes on the request line
    addresses: list[str]  # what `host` resolved to, every one checked


def check_url(url: str, asked: str | None = None, resolve: bool = True) -> _Target:
    """Check that `url` may be fetched, and (with `resolve`) what to connect to.

    `asked` is the address the person gave, for messages, when `url` is a redirect.
    Without `resolve` only what the address itself says is checked (its form, and an
    address written as numbers): quick, for refusing a bad address before any work.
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
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as error:
        raise _fetch_failed(asked, f"{via}the name {host} could not be found ({error})") from None
    addresses = list(dict.fromkeys(entry[4][0] for entry in found))
    # Every address must pass, not just one: the connection could go to any of them.
    for address in addresses:
        check(address)
    return _Target(parts.scheme, host, port, path, addresses)


class _PinnedConnection(http.client.HTTPConnection):
    """An HTTP(S) connection to one checked address, naming the host in its request (and,
    for https, checking the host's certificate), so no second lookup is made."""

    def __init__(self, target: _Target, address: str, timeout: float) -> None:
        super().__init__(target.host, target.port, timeout=timeout)
        self.address = address
        self.tls = ssl.create_default_context() if target.scheme == "https" else None
        self.default_port = 443 if self.tls else 80  # so the Host header leaves out a default port
        # Kept here too: `http.client` lets go of `sock` once a response that ends the
        # connection arrives, but the timeout must still be set while it is read.
        self.raw: socket.socket | None = None

    def connect(self) -> None:
        self.sock = socket.create_connection((self.address, self.port), self.timeout)
        if self.tls is not None:
            self.sock = self.tls.wrap_socket(self.sock, server_hostname=self.host)
        self.raw = self.sock


def _remaining(deadline: float, asked: str) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise _fetch_failed(asked, f"it took longer than {FETCH_TIMEOUT_SECONDS:g} seconds")
    return left


def _open(target: _Target, deadline: float, asked: str) -> tuple[_PinnedConnection, http.client.HTTPResponse]:
    """Connect to the first of the target's addresses that answers and send the request."""
    last_error: OSError | None = None
    for address in target.addresses:
        connection = _PinnedConnection(target, address, _remaining(deadline, asked))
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
            connection.raw.settimeout(_remaining(deadline, asked))
            return connection, connection.getresponse()
        except ssl.SSLCertVerificationError:
            connection.close()
            raise
        except OSError as error:
            connection.close()
            last_error = error
            if isinstance(error, TimeoutError):
                raise
    raise last_error or OSError("no address to connect to")


def fetch(
    url: str,
    on_progress: Callable[[int, int | None], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Fetched:
    """Fetch one page or file, following at most `MAX_REDIRECTS` redirects.

    `on_progress(done, total)` is called as bytes arrive (`total` is None when the server
    does not say). `should_stop()` is asked between chunks; if true, `FetchStopped`.
    Every failure is `LabError("fetch_failed")` naming the address and the reason.
    """
    deadline = time.monotonic() + FETCH_TIMEOUT_SECONDS
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        target = check_url(current, asked=url)
        try:
            connection, response = _open(target, deadline, url)
        except LabError:
            raise
        except TimeoutError:
            raise _fetch_failed(url, f"it took longer than {FETCH_TIMEOUT_SECONDS:g} seconds") from None
        except ssl.SSLCertVerificationError as error:
            raise _fetch_failed(url, f"the server's certificate could not be checked ({error.verify_message})") from None
        except ssl.SSLError as error:
            raise _fetch_failed(url, f"the secure connection failed ({error.reason or error})") from None
        except http.client.HTTPException as error:
            raise _fetch_failed(url, f"the server's answer was not valid HTTP ({type(error).__name__})") from None
        except OSError as error:
            raise _fetch_failed(url, f"could not connect to {target.host} ({error.strerror or error})") from None
        try:
            if response.status in _REDIRECTS:
                location = response.getheader("Location")
                if not location:
                    raise _fetch_failed(url, f"the server answered {response.status} but said nowhere to go")
                current = urljoin(current, location.strip())
                continue
            if response.status != 200:
                raise _fetch_failed(url, f"the server answered {response.status} {response.reason}".rstrip())
            encoding = (response.getheader("Content-Encoding") or "identity").strip().lower()
            if encoding != "identity":
                raise _fetch_failed(url, f"the server sent it compressed ({encoding}), which the lab does not unpack")
            media_type, _, parameters = (response.getheader("Content-Type") or "").partition(";")
            charset = re.search(r"charset\s*=\s*\"?([\w.:-]+)", parameters, re.IGNORECASE)
            data = _read_capped(connection, response, deadline, url, on_progress, should_stop)
            return Fetched(
                url=url,
                final_url=current,
                fetched_at=_now(),
                content_type=media_type.strip().lower(),
                charset=charset.group(1).lower() if charset else None,
                data=data,
            )
        except TimeoutError:
            raise _fetch_failed(url, f"it took longer than {FETCH_TIMEOUT_SECONDS:g} seconds") from None
        except (http.client.HTTPException, OSError) as error:
            raise _fetch_failed(url, f"the connection broke while reading ({type(error).__name__})") from None
        finally:
            connection.close()
    raise _fetch_failed(url, f"it redirected more than {MAX_REDIRECTS} times")


def _read_capped(connection, response, deadline: float, asked: str, on_progress, should_stop) -> bytes:
    """The response body, read a chunk at a time and refused once it passes `MAX_BYTES`.

    The server's Content-Length is used to refuse early and to show progress, never to
    decide how much to accept: the count of bytes that actually arrived decides.
    """
    total = response.length  # None when the server does not say
    too_large = f"it is larger than the limit of {MAX_BYTES // 1_000_000} MB"
    if total is not None and total > MAX_BYTES:
        raise _fetch_failed(asked, too_large, "Download a smaller file, or split it and upload the parts.")
    received = bytearray()
    while True:
        if should_stop is not None and should_stop():
            raise FetchStopped
        if response.isclosed():
            return bytes(received)  # all of it has arrived (and `http.client` closed the socket)
        connection.raw.settimeout(_remaining(deadline, asked))
        # `read1` returns whatever has arrived (up to CHUNK), so a server sending a byte
        # at a time still lets the deadline and the stop flag be looked at between bytes.
        chunk = response.read1(CHUNK)
        if not chunk:
            return bytes(received)
        received += chunk
        if len(received) > MAX_BYTES:
            raise _fetch_failed(asked, too_large, "Download a smaller file, or split it and upload the parts.")
        if on_progress is not None:
            on_progress(len(received), total)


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


def fetched_text(fetched: Fetched) -> str:
    """The text of what was fetched; `fetch_failed` naming the reason when it is not text.

    The encoding is the one the server names; for a page that names none, the one its
    own `<meta charset>` names near the top; else UTF-8.
    """
    kind = fetched_kind(fetched)
    charset = fetched.charset
    if charset is None and kind == "html":
        declared = _META_CHARSET.search(fetched.data[:4096])
        charset = declared.group(1).decode("ascii").lower() if declared else None
    try:
        return extract(fetched.data, kind, charset or "utf-8")
    except Unreadable as error:
        what = f" (the server called it {fetched.content_type})" if fetched.content_type else ""
        raise _fetch_failed(
            fetched.url,
            f"what came back{what} gave no text: {str(error).rstrip('.')}",
            "The lab reads plain text, Markdown, HTML and PDF. Check the address leads to one of those.",
        ) from None
