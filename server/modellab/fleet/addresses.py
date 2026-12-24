"""Machine addresses: what a person may type, where it may lead, and what kind it is.

The control lab connects out to an address a person typed, so the address must not
become a way to reach things that are not machines. The rules, from the design's
threat model ("The control lab's own page and network used as a scanner"):

- Only `http://host:port`: no user, path, query or fragment, the port always written.
  `https` is refused with the reason that it is not in this release.
- A host is a plain ASCII host name (letters, digits, hyphens and dots, no dot at the
  end), a dotted IPv4 address written as four numbers from 0 to 255, or an IPv6
  literal in brackets without a zone. Other spellings of an IPv4 address that the
  system's resolver would also accept (`2130706433`, `0x7f.1`, `0177.0.0.1`, `127.1`)
  are refused, so what is checked is what is shown. Unicode names are refused; their
  `xn--` form is an ordinary ASCII name.
- A name is resolved **once per exchange** (`resolve`), every address it gives is
  checked, and the connection is then made to a checked address (see `client.py`),
  so a name cannot resolve to something else between the check and the connection.
  Exchanges that ask for a name while its lookup is still running share that lookup's
  answer, so a name whose resolver hangs holds one thread and stalls no other name.
- Refused, in IPv4 and IPv6 and in every IPv6 form that carries an IPv4 address
  (IPv4-mapped, IPv4-compatible, NAT64, 6to4, Teredo): unspecified addresses
  (`0.0.0.0/8`, `::`), link-local addresses (`169.254.0.0/16`, `fe80::/10`, where the
  cloud metadata services live), the other known cloud metadata addresses, multicast,
  broadcast (`255.255.255.255` and this computer's own broadcast addresses), and the
  control lab's own listening port on a loopback address or on any of this computer's
  own addresses (on every address, if this computer's addresses cannot be read).
- Loopback and private addresses stay allowed: an SSH tunnel's local end is loopback,
  home machines are private, and the tests run their fake machine on `127.0.0.1` on a
  port of their own.

The ports 8321 and 8399 are not refused as such: a machine may well listen on 8321.
The control lab's own port is refused wherever it would reach the control lab itself.
"""

import ipaddress
import re
import socket
import threading
import time
from dataclasses import dataclass
from typing import Literal

import psutil

from modellab.fleet.errors import FleetError

MAX_ADDRESS_LENGTH = 300
MAX_RESOLVED = 16
"""At most this many addresses of one name are kept, in the resolver's order."""
RESOLVE_TIMEOUT_S = 5.0
"""How long a name may take to resolve when no exchange deadline is given."""

AddressKind = Literal["loopback", "private", "other"]

_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_DOTTED_QUAD = re.compile(r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])(?:\.(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])){3}")
_NUMERIC_LABEL = re.compile(r"0x[0-9a-f]*|[0-9]+")
_PORT = re.compile(r"[1-9][0-9]{0,4}")
_IPV6_LITERAL = re.compile(r"[0-9a-f:.]+")

PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "fc00::/7")
)
"""Private-network ranges, as the send confirmation names them (100.64.0.0/10 is the
range Tailscale uses)."""

CLOUD_METADATA = frozenset(
    ipaddress.ip_address(ip)
    for ip in (
        "fd00:ec2::254",  # Amazon's IPv6 instance metadata
        "fd20:ce::254",  # Google Cloud's IPv6 instance metadata
        "100.100.100.200",  # Alibaba Cloud's instance metadata
        "192.0.0.192",  # Oracle Cloud's older instance metadata
    )
)
"""Metadata addresses outside the link-local ranges (169.254.169.254 is link-local)."""

_UNSPECIFIED_V4 = ipaddress.ip_network("0.0.0.0/8")
_LINK_LOCAL_V4 = ipaddress.ip_network("169.254.0.0/16")
_NAT64 = (ipaddress.ip_network("64:ff9b::/96"), ipaddress.ip_network("64:ff9b:1::/48"))
_LIMITED_BROADCAST = ipaddress.ip_address("255.255.255.255")
_KIND_ORDER = {"loopback": 0, "private": 1, "other": 2}

MAX_LOOKUPS_IN_FLIGHT = 32
"""At most this many different names are looked up at once. A name past this limit is
refused at once with `fleet_busy_here` (it was never looked up, so the machine was not
asked), rather than queued behind names that hang."""

_lookups: dict[tuple[str, int], "_Lookup"] = {}
_lookups_lock = threading.Lock()


@dataclass(frozen=True)
class Address:
    """A machine's address as typed: a lower-case name (an IPv6 literal without its
    brackets) and the port."""

    name: str
    port: int

    @property
    def host(self) -> str:
        """The `Host` header the control lab sends and signs: `name:port`, the port
        always written, an IPv6 literal in brackets."""
        return f"[{self.name}]:{self.port}" if ":" in self.name else f"{self.name}:{self.port}"

    @property
    def text(self) -> str:
        """The address as the lab shows and stores it."""
        return f"http://{self.host}"


@dataclass(frozen=True)
class ResolvedAddress:
    """The checked addresses of one exchange: `ip` is the first to try, `ips` all of
    them in the resolver's order, and `kind` the widest kind among them."""

    ip: str
    kind: AddressKind
    ips: tuple[str, ...]


def _refuse(problem: str, message: str, hint: str) -> FleetError:
    return FleetError("fleet_address", message, hint, status=400, detail={"problem": problem})


_FORM_HINT = "Write the address as http://name:port, for example http://192.168.1.20:8321."


def parse_address(text: str) -> Address:
    """The address in `text`, or FleetError `fleet_address` naming the problem.

    `detail["problem"]` is one of `empty`, `too_long`, `characters`, `https`, `scheme`,
    `fragment`, `query`, `path`, `user`, `port`, `name`, `trailing_dot` and
    `ipv4_spelling`. Leading and trailing white space is ignored and a single `/`
    after the port is allowed (it is no path). The message never repeats what was
    typed, which may hold a key pasted into the wrong field.
    """
    if not isinstance(text, str):
        raise _refuse("empty", "No address was given.", _FORM_HINT)
    text = text.strip()
    if not text:
        raise _refuse("empty", "No address was given.", _FORM_HINT)
    if len(text) > MAX_ADDRESS_LENGTH:
        raise _refuse("too_long", f"The address is longer than {MAX_ADDRESS_LENGTH} characters.", _FORM_HINT)
    if any(not ("\x21" <= c <= "\x7e") and (c.isspace() or not c.isprintable()) for c in text):
        raise _refuse("characters", "The address holds spaces or control characters.", _FORM_HINT)
    scheme, separator, rest = text.partition("://")
    if not separator or not scheme.isascii() or scheme.lower() not in {"http", "https"}:
        raise _refuse("scheme", "The address must start with http://.", _FORM_HINT)
    if scheme.lower() == "https":
        raise _refuse(
            "https",
            "Addresses starting with https:// are not in this release: machines are reached over plain HTTP.",
            "Use http://. To keep the traffic private, reach the machine through an SSH tunnel or a private network.",
        )
    if "#" in rest:
        raise _refuse("fragment", "The address has a fragment (a part after #).", _FORM_HINT)
    if "?" in rest:
        raise _refuse("query", "The address has a query (a part after ?).", _FORM_HINT)
    authority, slash, path = rest.partition("/")
    if slash and path:
        raise _refuse("path", "The address has a path after the port.", _FORM_HINT)
    if "@" in authority:
        raise _refuse("user", "The address has a user name or password in it.", "Leave them out: the fleet key is typed in its own field.")
    if authority.startswith("["):
        literal, bracket, after = authority[1:].partition("]")
        if not bracket or not after.startswith(":"):
            raise _refuse("port", "The address has no port.", _FORM_HINT)
        name, port_text = _ipv6_name(literal), after[1:]
    else:
        name, colon, port_text = authority.rpartition(":")
        if not colon:
            name = authority
        if not name:
            raise _refuse("name", "The address has no host name.", _FORM_HINT)
        if ":" in name:
            raise _refuse("name", "An IPv6 address must be written in brackets.", "For example http://[fd00::1]:8321.")
        if not colon:
            raise _refuse("port", "The address has no port.", "Add the port the machine's lab listens on, for example :8321.")
        name = _host_name(name)
    if _PORT.fullmatch(port_text) is None or not 1 <= int(port_text) <= 65535:
        raise _refuse("port", "The port must be a whole number from 1 to 65535, without leading zeros.", _FORM_HINT)
    return Address(name, int(port_text))


def _ipv6_name(literal: str) -> str:
    literal = literal.lower()
    if _IPV6_LITERAL.fullmatch(literal) is None or ":" not in literal:
        raise _refuse("name", "The part in brackets is not an IPv6 address.", "For example http://[fd00::1]:8321.")
    try:
        ipaddress.IPv6Address(literal)
    except ValueError:
        raise _refuse("name", "The part in brackets is not an IPv6 address.", "For example http://[fd00::1]:8321.") from None
    return literal


def _host_name(name: str) -> str:
    if not name.isascii():
        raise _refuse(
            "name",
            "The host name has characters other than the letters a to z, digits, hyphens and dots.",
            "Use the machine's plain name or its address; for a name in another script, use its xn-- form.",
        )
    name = name.lower()
    if name.endswith("."):
        raise _refuse("trailing_dot", "The host name ends with a dot.", "Leave out the dot at the end.")
    labels = name.split(".")
    numeric = all(_NUMERIC_LABEL.fullmatch(label) for label in labels)
    if numeric or labels[-1].isdigit() or _inet_aton_accepts(name):
        if _DOTTED_QUAD.fullmatch(name) is None:
            raise _refuse(
                "ipv4_spelling",
                "That is not an IPv4 address written as four numbers from 0 to 255.",
                "Write it as four numbers separated by dots, without leading zeros, for example 192.168.1.20.",
            )
        return name
    if len(name) > 253 or not all(_LABEL.fullmatch(label) for label in labels):
        raise _refuse(
            "name",
            "That is not a host name: use letters a to z, digits and hyphens, in parts separated by single dots.",
            _FORM_HINT,
        )
    return name


def _inet_aton_accepts(name: str) -> bool:
    try:
        socket.inet_aton(name)
    except OSError:
        return False
    return True


def _embedded_v4(ip: ipaddress.IPv6Address) -> list[ipaddress.IPv4Address]:
    """Every IPv4 address an IPv6 address carries in a form that can route to it."""
    found = []
    if ip.ipv4_mapped is not None:
        found.append(ip.ipv4_mapped)
    if ip.sixtofour is not None:
        found.append(ip.sixtofour)
    if ip.teredo is not None:
        found.extend(ip.teredo)
    if any(ip in net for net in _NAT64) or (int(ip) >> 32 == 0 and int(ip) > 1):
        # NAT64 and the old IPv4-compatible form (::a.b.c.d) keep it in the last 32 bits.
        found.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    return found


def _rule(ip, *, port: int, own_port: int, own: frozenset[str] | None, broadcast: frozenset[str]) -> str | None:
    """The rule that refuses `ip` at `port`, or None. `own` is None when this computer's
    addresses could not be read: then any address might be its own, and `own_port` is
    refused on every address (the rule fails closed)."""
    candidates = [ip] + (_embedded_v4(ip) if ip.version == 6 else [])
    for candidate in candidates:
        if candidate.is_unspecified or (candidate.version == 4 and candidate in _UNSPECIFIED_V4):
            return "unspecified"
        if candidate.is_link_local or (candidate.version == 4 and candidate in _LINK_LOCAL_V4):
            return "link_local"
        if candidate.is_multicast:
            return "multicast"
        if candidate == _LIMITED_BROADCAST or str(candidate) in broadcast:
            return "broadcast"
        if candidate in CLOUD_METADATA:
            return "cloud_metadata"
    if port == own_port and (own is None or any(c.is_loopback or str(c) in own for c in candidates)):
        return "own_port"
    return None


_RULE_WORDS = {
    "unspecified": "an unspecified address (0.0.0.0 or ::), which means this computer",
    "link_local": "a link-local address (169.254.0.0/16 or fe80::/10), where cloud metadata services live",
    "cloud_metadata": "a cloud provider's metadata address",
    "multicast": "a multicast address",
    "broadcast": "a broadcast address",
    "own_port": "this lab itself (its own port on this computer)",
}


def _kind(ip) -> AddressKind:
    effective = ip.ipv4_mapped if ip.version == 6 and ip.ipv4_mapped is not None else ip
    if effective.is_loopback:
        return "loopback"
    if any(effective.version == net.version and effective in net for net in PRIVATE_NETWORKS):
        return "private"
    return "other"


def _own_addresses() -> tuple[frozenset[str] | None, frozenset[str]]:
    """This computer's own addresses and its interfaces' broadcast addresses; the own
    addresses are None when the interfaces cannot be listed."""
    own: set[str] = set()
    broadcast: set[str] = set()
    try:
        interfaces = psutil.net_if_addrs()
    except (OSError, RuntimeError, psutil.Error):
        return None, frozenset()
    for entries in interfaces.values():
        for entry in entries:
            if entry.family not in (socket.AF_INET, socket.AF_INET6):
                continue
            for value, into in ((entry.address, own), (entry.broadcast, broadcast)):
                if not value:
                    continue
                try:
                    into.add(str(ipaddress.ip_address(value.split("%", 1)[0])))
                except ValueError:
                    continue
    return frozenset(own), frozenset(broadcast)


def _unreachable(reason: str) -> FleetError:
    words = {
        "name_not_found": ("The machine's name was not found.", "Check the name, or use the machine's address instead."),
        "timeout": ("Finding the machine's address took too long.", "Check the network, then check again."),
    }[reason]
    return FleetError("fleet_unreachable", words[0], words[1], status=502, detail={"reason": reason})


class _Lookup:
    """One call to the system's resolver for one name and port, on a thread of its own.

    `getaddrinfo` cannot be interrupted, so a lookup that outlives its exchange's
    deadline keeps its thread until the resolver answers. While it runs, later
    exchanges with the same name and port wait on it instead of asking again; once it
    has answered it is forgotten, so no answer is ever kept for a later exchange.
    """

    def __init__(self, key: tuple[str, int]):
        self.key = key
        self.done = threading.Event()
        self.answers: list | None = None
        self.failed = False
        self.thread = threading.Thread(target=self._run, name=f"fleet-resolve-{key[0]}", daemon=True)

    def _run(self) -> None:
        try:
            self.answers = socket.getaddrinfo(
                self.key[0], self.key[1], type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP
            )
        except Exception:  # gaierror, UnicodeError, OSError: the name was not found
            self.failed = True
        finally:
            with _lookups_lock:
                if _lookups.get(self.key) is self:
                    del _lookups[self.key]
            self.done.set()


def _start_lookup(address: Address) -> _Lookup | None:
    """The running lookup of `address`, started now if none is running, or None when
    `MAX_LOOKUPS_IN_FLIGHT` other names are already being looked up."""
    key = (address.name, address.port)
    with _lookups_lock:
        running = _lookups.get(key)
        if running is not None:
            return running
        if len(_lookups) >= MAX_LOOKUPS_IN_FLIGHT:
            return None
        lookup = _lookups[key] = _Lookup(key)
    try:
        lookup.thread.start()
    except BaseException:
        with _lookups_lock:
            if _lookups.get(key) is lookup:
                del _lookups[key]
        raise
    return lookup


def _lookup(address: Address, deadline: float) -> list[str]:
    """The addresses `address.name` resolves to, asked once, within `deadline`.

    A name whose resolver hangs holds one thread, whatever the number of exchanges
    that ask for it, so it cannot stall the lookups of other names (lab-ryv)."""
    lookup = _start_lookup(address)
    if lookup is None:
        raise FleetError(
            "fleet_busy_here",
            f"This lab is already waiting on {MAX_LOOKUPS_IN_FLIGHT} machine names to be found.",
            "Try again in a moment.",
            status=503,
            detail={"waiting_on": "names", "limit": MAX_LOOKUPS_IN_FLIGHT},
        )
    if not lookup.done.wait(timeout=max(0.0, deadline - time.monotonic())):
        raise _unreachable("timeout")
    if lookup.failed or lookup.answers is None:
        raise _unreachable("name_not_found")
    answers = lookup.answers
    found: list[str] = []
    for family, _type, _proto, _name, sockaddr in answers:
        if family not in (socket.AF_INET, socket.AF_INET6):
            continue
        text = str(sockaddr[0]).split("%", 1)[0]
        if text not in found:
            found.append(text)
    return found[:MAX_RESOLVED]


def resolve(address: Address, *, own_port: int, deadline: float | None = None) -> ResolvedAddress:
    """Resolve `address` once and check every address it gives.

    An IP literal is used as it is, without asking any resolver. Raises FleetError
    `fleet_address_refused` (status 400, `detail["rule"]` one of `unspecified`,
    `link_local`, `cloud_metadata`, `multicast`, `broadcast`, `own_port`) if any of
    them is refused, and `fleet_unreachable` (`detail["reason"]` `name_not_found` or
    `timeout`) when the name cannot be resolved by `deadline` (a `time.monotonic`
    reading), and `fleet_busy_here` (status 503) when `MAX_LOOKUPS_IN_FLIGHT` other
    names are still being looked up. An IPv4-mapped address is returned as the IPv4 address it holds.
    """
    if deadline is None:
        deadline = time.monotonic() + RESOLVE_TIMEOUT_S
    try:
        texts = [str(ipaddress.ip_address(address.name))]
    except ValueError:
        texts = _lookup(address, deadline)
    if not texts:
        raise _unreachable("name_not_found")
    own, broadcast = _own_addresses()
    ips = []
    for text in texts:
        try:
            ip = ipaddress.ip_address(text)
        except ValueError:
            continue
        rule = _rule(ip, port=address.port, own_port=own_port, own=own, broadcast=broadcast)
        if rule is not None:
            if rule == "own_port" and own is None:
                message = (
                    "That port is this lab's own, and this computer's addresses could not be read to tell "
                    "whether the address is this computer, so the lab does not connect to it."
                )
            else:
                message = f"That address leads to {_RULE_WORDS[rule]}, which the lab does not connect to."
            raise FleetError(
                "fleet_address_refused",
                message,
                "Use the address of the other machine's lab.",
                status=400,
                detail={"rule": rule},
            )
        ips.append(ip.ipv4_mapped if ip.version == 6 and ip.ipv4_mapped is not None else ip)
    if not ips:
        raise _unreachable("name_not_found")
    ordered = list(dict.fromkeys(str(ip) for ip in ips))
    kind = max((_kind(ip) for ip in ips), key=_KIND_ORDER.__getitem__)
    return ResolvedAddress(ip=ordered[0], kind=kind, ips=tuple(ordered))
