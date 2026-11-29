"""Read a bounded set of public pages from one origin in the dataset build child.

Each request, including robots.txt and each redirect, uses the pinned fetcher for
one hop. Only the lab's own staging directory receives files. Page addresses and
the outcomes of the visits are returned for the dataset's provenance.
"""

import hashlib
import re
import time
from collections import Counter, deque
from datetime import UTC, datetime
from email.message import Message
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit, urlunsplit

from modellab.datasets import fetch
from modellab.datasets.extract import Unreadable, decode_text, html_to_text
from modellab.datasets.sources import MAX_BYTES
from modellab.errors import LabError

AGENT = "ModelLab"
ROBOTS_BYTES = 512_000
MAX_ADDRESS = 2000
# Bound long "next" chains and calendars that generate many queries on one path.
MAX_LINK_DEPTH = 8
MAX_ADDRESSES_PER_PATH = 8
_UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
_PERCENT = re.compile(r"%([0-9a-fA-F]{2})")
_REDIRECT = {301, 302, 303, 307, 308}


def _octets(value: str) -> str:
    """Compare percent-encoded unreserved characters as their literal equivalents."""
    def normalise(match):
        byte = chr(int(match[1], 16))
        return byte if byte in _UNRESERVED else match[0].upper()

    return _PERCENT.sub(normalise, quote(value, safe="/:?@!$&'()*+,;=%-._~"))


def _path(value: str) -> str:
    # Different web servers handle encoded separators, double encoding and dot
    # segments differently. Only request paths with an unambiguous folder boundary.
    if not value.startswith("/") or value.startswith("//") or re.search(r"%(?:2f|5c|25)", value, re.I):
        raise ValueError
    decoded = unquote(value)
    if "\\" in decoded or any(ord(char) < 32 or ord(char) == 127 for char in decoded):
        raise ValueError
    if any(segment.partition(";")[0] in (".", "..") for segment in decoded.split("/")):
        raise ValueError
    return _octets(value)


def _address(url: str) -> str:
    if len(url) > MAX_ADDRESS or any(ord(char) < 32 or ord(char) == 127 for char in url) or "\\" in url:
        raise ValueError
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None or parts.password is not None:
        raise ValueError
    # A port is part of the origin, even when two services use the same name.
    host = parts.hostname
    if ":" in host:
        host = f"[{host}]"
    if parts.port == 0:
        raise ValueError
    if parts.port is not None and parts.port != (443 if parts.scheme == "https" else 80):
        host += f":{parts.port}"
    return urlunsplit((parts.scheme, host, _path(parts.path or "/"), _octets(parts.query), ""))


def _within(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix.rstrip("/") + "/")


def check_start(start_url: str, path_prefix: str = "/") -> str:
    """Validate the start and prefix without looking up any name or making a request."""
    try:
        url = _address(start_url)
        prefix = _path(path_prefix)
        if len(path_prefix) > MAX_ADDRESS or "?" in path_prefix or "#" in path_prefix or not _within(urlsplit(url).path, prefix):
            raise ValueError
    except (ValueError, UnicodeError):
        raise LabError("bad_site", "Give a web address inside the chosen path prefix.",
                       "Use an http or https address and an absolute path such as /guides.") from None
    fetch.check_url(url, resolve=False)
    return url


def _matches(pattern: str, path: str) -> bool:
    """Robots wildcards and final $, without backtracking on a site's pattern."""
    exact = pattern.endswith("$")
    parts = (pattern[:-1] if exact else pattern).replace("$", "%24").split("*")
    if len(parts) == 1:
        return path == parts[0] if exact else path.startswith(parts[0])
    if not path.startswith(parts[0]):
        return False
    offset = len(parts[0])
    for part in parts[1:-1]:
        found = path.find(part, offset)
        if found < 0:
            return False
        offset = found + len(part)
    return path.endswith(parts[-1], offset) if exact else path.find(parts[-1], offset) >= 0


class _Robots:
    """Combine matching user-agent groups. The longest matching rule wins, with Allow winning ties."""

    def __init__(self, text: str = ""):
        groups = []
        agents, directives = [], []
        for line in text.splitlines():
            field, sep, value = line.partition("#")[0].partition(":")
            field, value = field.strip().lower(), value.strip()
            if not sep:
                continue
            if field == "user-agent":
                if directives:
                    groups.append((agents, directives))
                    agents, directives = [], []
                agents.append(value.lower())
            elif agents and field in ("allow", "disallow", "crawl-delay", "request-rate"):
                directives.append((field, value))
        groups.append((agents, directives))
        match = AGENT.lower() if any(AGENT.lower() in agents for agents, _ in groups) else "*"
        self.rules = []
        self.delay = 0.0
        for agents, directives in groups:
            if match not in agents:
                continue
            for field, value in directives:
                if field in ("allow", "disallow") and value:
                    self.rules.append((_octets(value), field == "allow"))
                elif field == "crawl-delay" and re.fullmatch(r"\d+(\.\d+)?", value, re.ASCII):
                    self.delay = max(self.delay, float(value))
                elif field == "request-rate":
                    rate = re.fullmatch(r"([0-9]{1,9})/([0-9]{1,9})", value)
                    if rate and int(rate[1]) > 0:
                        self.delay = max(self.delay, int(rate[2]) / int(rate[1]))

    def allows(self, url: str) -> bool:
        parts = urlsplit(url)
        path = parts.path + ("?" + parts.query if parts.query else "")
        # A site's %2A and %24 rules name literal URI characters (RFC 9309,
        # figure 6). Only the unescaped * and final $ in the rule are operators.
        path = path.replace("*", "%2A").replace("$", "%24")
        best = (-1, True)
        for pattern, allow in self.rules:
            if _matches(pattern, path):
                # Count octets, with each escaped octet counting once.
                best = max(best, (len(_PERCENT.sub("x", pattern.rstrip("$").replace("*", ""))), allow))
        return best[1]


class _Links(HTMLParser):
    def __init__(self, base: str, enqueue):
        super().__init__()
        self.base = base
        self.has_base = False
        self.enqueue = enqueue

    def handle_starttag(self, tag, attrs):
        if tag not in ("a", "area", "base"):
            return
        href = dict(attrs).get("href")
        if not href or len(href) > MAX_ADDRESS:
            return
        try:
            address = urljoin(self.base, href)
        except ValueError:
            return
        if tag == "base":
            if not self.has_base:
                self.base, self.has_base = address, True
        else:
            self.enqueue(address)


class _VisitSkipped(Exception):
    """A listed page is outside the crawl or cannot supply text. Other visits may proceed."""


class _Site:
    def __init__(self, start, prefix, max_bytes, interval, should_stop):
        parts = urlsplit(start)
        self.origin = parts.scheme, parts.netloc
        self.robots_url = urlunsplit((*self.origin, "/robots.txt", "", ""))
        self.prefix = prefix
        self.robots = _Robots()
        self.max_bytes = max_bytes
        self.bytes = 0
        self.visited = set()
        self.scheduled = set()
        self.addresses_per_path = Counter()
        self.interval = interval
        self.last_finished = None
        self.should_stop = should_stop

    def allowed(self, address, *, robots=False):
        try:
            url = _address(address)
        except (ValueError, UnicodeError):
            return None
        parts = urlsplit(url)
        if (parts.scheme, parts.netloc) != self.origin:
            return None
        if robots and url == self.robots_url:
            return url
        if _within(parts.path, self.prefix) and (robots or self.robots.allows(url)):
            return url
        return None

    def reserve(self, url):
        """Reserve a distinct address when scheduling a link or accepting a redirect."""
        if url in self.scheduled:
            return True
        path = urlsplit(url).path
        if self.addresses_per_path[path] >= MAX_ADDRESSES_PER_PATH:
            return False
        self.scheduled.add(url)
        self.addresses_per_path[path] += 1
        return True

    def wait(self):
        while True:
            if self.should_stop and self.should_stop():
                raise fetch.FetchStopped
            if self.last_finished is None:
                return
            remaining = self.last_finished + max(self.interval, self.robots.delay) - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 0.05))

    def read(self, answer, robots):
        remaining = self.max_bytes - self.bytes
        limit = min(remaining, ROBOTS_BYTES if robots else MAX_BYTES)
        length = answer.headers.get("content-length", "")
        expected = int(length) if length.isascii() and length.isdecimal() and len(length) < 20 else None

        def check(size):
            if size > remaining:
                raise LabError("dataset_too_large", f"The crawl exceeds its allowance of {self.max_bytes:,} bytes.",
                               "Choose fewer pages or make the dataset from fewer sources.")
            if size > limit:
                raise LabError("source_too_large", f"{answer.url} exceeds the {limit:,} bytes allowed for this file.")

        if expected is not None:
            check(expected)
        if answer.headers.get("content-encoding", "identity").strip().lower() != "identity":
            raise _VisitSkipped("The server sent compressed content.")
        body = bytearray()
        for chunk in answer.chunks():
            check(len(body) + len(chunk))
            self.bytes += len(chunk)
            body.extend(chunk)
        if expected is not None and len(body) != expected:
            raise LabError("fetch_failed", f"The connection closed before all of {answer.url} arrived.")
        return bytes(body)

    def request(self, url, visit, *, depth=0, robots=False):
        """Redirects return to the same checks and wait before another pinned GET."""
        for hop in range(fetch.MAX_REDIRECTS + 1):
            if url in self.visited:
                raise _VisitSkipped("This address was already visited.")
            if not robots:
                if depth + hop > MAX_LINK_DEPTH or not self.reserve(url):
                    raise _VisitSkipped("The redirect reached the crawl's depth or per-path address limit.")
                visit["depth"] = depth + hop
            self.wait()
            self.visited.add(url)
            visit["final_url"] = url
            with fetch.open_stream(url, {"User-Agent": f"{AGENT}/1.0"}, should_stop=self.should_stop,
                                   follow_redirects=False) as answer:
                visit["http_status"] = answer.status
                if answer.status in _REDIRECT:
                    location = answer.headers.get("location")
                    try:
                        following = self.allowed(urljoin(url, location), robots=robots) if location else None
                    except ValueError:
                        following = None
                    if following is None:
                        raise _VisitSkipped("The redirect is outside the allowed site, path or robots.txt rules.")
                    visit.setdefault("redirects", []).append(url)
                    url = following
                elif robots and answer.status in (404, 410):
                    return b"", ""
                elif answer.status in (429, 503):
                    raise LabError("fetch_failed", f"The site asked the crawl to stop (HTTP {answer.status} at {url}).",
                                   "Wait before trying again.")
                elif answer.status != 200:
                    raise _VisitSkipped(f"The server answered HTTP {answer.status}.")
                else:
                    return self.read(answer, robots), answer.headers.get("content-type", "")
            self.last_finished = time.monotonic()
        raise _VisitSkipped("The page redirected too many times.")

    def load_robots(self):
        try:
            body, _ = self.request(self.robots_url, {}, robots=True)
            self.robots = _Robots(body.decode("utf-8-sig"))
        except (_VisitSkipped, UnicodeError) as error:
            raise LabError("site_robots", f"Could not read robots.txt from {self.robots_url}. {error}",
                           "Check that the site allows a crawler to read its rules.") from None
        self.last_finished = time.monotonic()


def crawl(start_url: str, *, out: Path, max_bytes: int, path_prefix: str = "/", max_pages: int = 200,
          progress=None, should_stop=None, interval: float = 1.0) -> dict:
    """Read breadth first, returning text file entries, fetched page provenance and received bytes.

    `progress(done, max_pages, url)` counts visits even when a page gives no new text.
    The caller owns the fresh output directory and removes staging on a failure.
    """
    start = check_start(start_url, path_prefix)
    if not 1 <= max_pages <= 2000:
        raise LabError("bad_site", "Choose between 1 and 2,000 pages.")
    site = _Site(start, _path(path_prefix), max_bytes, interval, should_stop)
    site.load_robots()
    if not site.allowed(start):
        raise LabError("site_robots", f"The site's robots.txt disallows reading {start}.")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pages, entries = [], []
    content = {}
    text_bytes = 0
    queue = deque([(start, 0)])

    def enqueue(address):
        # Never build a frontier larger than the number of visits still available.
        if visit["depth"] >= MAX_LINK_DEPTH or len(queue) + len(pages) >= max_pages:
            return
        address = site.allowed(address)
        if address and address not in site.scheduled and address not in site.visited and site.reserve(address):
            queue.append((address, visit["depth"] + 1))

    while queue and len(pages) < max_pages:
        url, depth = queue.popleft()
        if url in site.visited:
            continue
        visit = {"url": url, "fetched_at": datetime.now(UTC).isoformat(timespec="seconds")}
        pages.append(visit)
        try:
            data, media = site.request(url, visit, depth=depth)
            header = Message()
            header["Content-Type"] = media
            final = visit["final_url"]
            kind = header.get_content_type()
            if kind not in ("text/html", "application/xhtml+xml", "text/plain"):
                raise _VisitSkipped(f"The server returned {kind}.")
            fetched = fetch.Fetched(url, final, visit["fetched_at"], kind, header.get_content_charset(), data)
            text = decode_text(data, fetch.fetched_encoding(fetched))
            if kind != "text/plain":
                links = _Links(final, enqueue)
                links.feed(text)
                links.close()
                text = html_to_text(text, skip_navigation=True)
            if not text.strip():
                raise _VisitSkipped("The page contained no readable text.")
            encoded = text.encode("utf-8")
            digest = hashlib.sha256(encoded).hexdigest()
            visit.update(bytes=len(data), text_sha256=digest)
            if digest in content:
                visit.update(status="duplicate", duplicate_of=content[digest])
            else:
                text_bytes += len(encoded)
                if text_bytes > max_bytes:
                    raise LabError("dataset_too_large", f"The extracted site text exceeds its allowance of {max_bytes:,} bytes.",
                                   "Choose fewer pages or make the dataset from fewer sources.")
                file = out / f"page-{len(entries) + 1:04d}.txt"
                with file.open("xb") as destination:
                    destination.write(encoded)
                content[digest] = final
                entries.append({"file": str(file.absolute()), "path": final, "kind": "text", "encoding": "utf-8",
                                "format": "txt" if kind == "text/plain" else "html"})
                visit["status"] = "kept"
        except (_VisitSkipped, Unreadable) as error:
            visit.update(status="skipped", reason=str(error))
        site.last_finished = time.monotonic()
        if progress:
            progress(len(pages), max_pages, visit["final_url"])
    return {"entries": entries, "pages": pages, "bytes": site.bytes, "text_bytes": text_bytes}
