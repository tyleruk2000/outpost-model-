"""The three read-only operations the lab offers against a directly selected local Outpost."""
import asyncio
import ipaddress
import json
import re
import time
import uuid
from collections import deque
from contextlib import contextmanager
from urllib.parse import urlsplit

import httpx

from modellab.errors import LabError

VERSION = "2026-07-28"
META = "io.modelcontextprotocol/"
MAX_ID = 2**53 - 1
DISCOVERY_BYTES = 128 * 1024
REPLY_BYTES = 32 * 1024
IDLE_SECONDS = 10
TOTAL_SECONDS = 30
LOCAL_RANGES = tuple(map(ipaddress.ip_network, (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8", "::1/128", "fc00::/7",
)))


def endpoint(address: str) -> str:
    """Canonicalise only literal local destinations and the pinned localhost alias."""
    invalid = LabError("outpost_address", "Enter a local Outpost address.",
                       "Use a private IP address or localhost, with an optional port and /mcp.", 422)
    if not address or len(address) > 256 or not address.isascii() or re.search(r'[\s\\@%?#\x00-\x1f\x7f]', address):
        raise invalid
    try:
        if address.count(":") >= 2 and re.fullmatch(r"[0-9A-Fa-f:]+", address):
            address = f"[{ipaddress.IPv6Address(address)}]"
        url = urlsplit(address if "://" in address else "http://" + address)
        if url.scheme not in {"http", "https"} or url.path not in {"", "/", "/mcp", "/mcp/"}:
            raise invalid
        if not re.fullmatch(r"(?:\[[0-9a-fA-F:]+\]|localhost|[0-9.]+)(?::[1-9][0-9]{0,4})?", url.netloc):
            raise invalid
        host = url.hostname
        if host != "localhost":
            ip = ipaddress.ip_address(host)
            if not any(ip in network for network in LOCAL_RANGES):
                raise invalid
            host = f"[{ip}]" if ip.version == 6 else str(ip)
        port = url.port
    except ValueError:
        raise invalid from None
    default = 443 if url.scheme == "https" else 80
    return f"{url.scheme}://{host}" + (f":{port}" if port and port != default else "") + "/mcp"


class Admission:
    """A per-lab allowance. All operations enter and leave on the ASGI event loop."""
    def __init__(self):
        self.active = 0
        self.tokens = 10.0
        self.updated = time.monotonic()
        self.minute = deque()

    @contextmanager
    def enter(self):
        now = time.monotonic()
        self.tokens = min(10.0, self.tokens + now - self.updated)
        self.updated = now
        while self.minute and self.minute[0] <= now - 60:
            self.minute.popleft()
        if self.active >= 2 or self.tokens < 1 or len(self.minute) >= 60:
            raise LabError("outpost_busy", "The lab’s Outpost request limit was reached.",
                           "Wait for active requests to finish, then try again in a moment.", 429)
        self.active += 1
        self.tokens -= 1
        self.minute.append(now)
        try:
            yield
        finally:
            self.active -= 1


def incompatible():
    return LabError("outpost_reply", "Outpost returned an unfamiliar reply.",
                    "Check the address and Outpost version. For a long search result, try a narrower search.", 502)


async def rpc(address, tool=None, arguments=None):
    """Call a fixed operation over one direct, cancellable connection without redirects."""
    if tool not in (None, "search_library", "read_passage"):
        raise ValueError("unknown Outpost library tool")
    address = endpoint(address)
    method = "tools/call" if tool else "tools/list"
    params = {"_meta": {META + "protocolVersion": VERSION, META + "clientCapabilities": {}}}
    headers = {"Mcp-Method": method, "MCP-Protocol-Version": VERSION,
               "Accept": "application/json", "Accept-Encoding": "identity"}
    if tool:
        headers["Mcp-Name"] = tool
        params.update(name=tool, arguments=arguments)
    identifier = uuid.uuid4().hex
    envelope = {"jsonrpc": "2.0", "id": identifier, "method": method, "params": params}
    target = httpx.URL(address)
    extensions = {}
    if target.host == "localhost":
        headers["Host"] = urlsplit(address).netloc
        target = target.copy_with(host="127.0.0.1")
        extensions["sni_hostname"] = "localhost"
    limit = REPLY_BYTES if tool else DISCOVERY_BYTES
    try:
        async with asyncio.timeout(TOTAL_SECONDS), httpx.AsyncClient(timeout=IDLE_SECONDS, trust_env=False,
                                                                    follow_redirects=False) as client:
            async with client.stream("POST", target, json=envelope, headers=headers, extensions=extensions) as response:
                if response.status_code == 429:
                    raise LabError("outpost_busy", "Outpost is receiving too many requests.", "Wait a minute and try again.", 429)
                if response.status_code != 200:
                    raise LabError("outpost_unavailable", f"Outpost answered with HTTP {response.status_code}.",
                                   "Check the local address and whether its library tools are available.", 502)
                if response.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
                    raise incompatible()
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise incompatible()
                data = bytearray()
                async for chunk in response.aiter_raw():
                    if len(data) + len(chunk) > limit:
                        raise LabError("outpost_reply_large", "Outpost returned more data than the lab accepts.",
                                       "Check the address or narrow the search.", 502)
                    data.extend(chunk)
        msg = json.loads(data.decode("utf-8"))
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or msg.get("id") != identifier or "error" in msg:
            raise incompatible()
        result = msg["result"]
        if result["resultType"] != "complete" or result["_meta"][META + "serverInfo"]["name"] != "outpost":
            raise incompatible()
        if tool is None:
            listed = result["tools"]
            if not isinstance(listed, list) or not all(isinstance(entry, dict) and isinstance(entry.get("name"), str) for entry in listed):
                raise incompatible()
            return {"available": {"search_library", "read_passage"} <= {entry["name"] for entry in listed}, "endpoint": address}
        content = result["content"]
        if result["isError"] is not False or not isinstance(content, list) or len(content) != 1 or content[0]["type"] != "text":
            raise incompatible()
        text = content[0]["text"]
        if not isinstance(text, str) or not text or len(text.encode("utf-16-le")) > 6000:
            raise incompatible()
        return text
    except (httpx.TimeoutException, TimeoutError):
        raise LabError("outpost_timeout", "Outpost took too long to answer.", "Try again when it is available.", 504) from None
    except httpx.HTTPError:
        raise LabError("outpost_connection", "The lab could not connect to Outpost.",
                       "Check the address, port and certificate if using HTTPS.", 502) from None
    except (KeyError, TypeError, UnicodeError, ValueError, RecursionError):
        raise incompatible() from None


def parse_search(text, query, page):
    """Accept Outpost's complete numbered rows with its matching header and count."""
    no_match = f'Nothing in the library\'s documents or notes matches "{query}". Try other words, or say the library does not hold it. Documents are added under Library.'
    if text == no_match:
        return {"results": [], "next_page": None}
    lines = text.split("\n")
    if not 3 <= len(lines) <= 8 or lines[0] != f'From the library, for "{query}":':
        raise incompatible()
    results = []
    ids = set()
    for line in lines[1:-1]:
        row = re.fullmatch(r"Passage ([1-9][0-9]{0,15}) \((document|note), (.+?)\): (.*)", line)
        if not row or int(row[1]) > MAX_ID or int(row[1]) in ids:
            raise incompatible()
        passage = int(row[1])
        ids.add(passage)
        hit = {"passage_id": passage, "kind": row[2], "label": row[3], "excerpt": row[4]}
        # Outpost does not escape this delimiter in titles, headings or excerpts.
        # Only the leading number and kind are certain when it occurs twice.
        if line.count("): ") > 1:
            hit.update(label="", excerpt="", display_text=line)
        results.append(hit)
    count = len(results)
    if lines[-1] == f"{count} in all." and page == 1:
        return {"results": results, "next_page": None}
    first = 6 * (page - 1) + 1
    last = first + count - 1
    for total in range(max(7, last), 31):
        suffix = f". Ask again with page {page + 1} for more." if last < total else "; that is the last page."
        if (count == 6 or total == last) and lines[-1] == f"Showing {first} to {last} of {total}{suffix}":
            return {"results": results, "next_page": page + 1 if last < total else None}
    raise incompatible()


def passage_heading(text, passage):
    """A successful RPC may still say that Outpost no longer holds this passage."""
    if text == f"There is no passage {passage} in the library's documents and notes. Search again with search_library.":
        raise LabError("outpost_passage_missing", "Outpost no longer holds this passage.", "Search again and choose another passage.", 404)
    heading, _, body = text.partition("\n")
    if not re.fullmatch(r"(?:Document|Note): \S.*", heading) or not body.strip():
        raise incompatible()
    return heading
