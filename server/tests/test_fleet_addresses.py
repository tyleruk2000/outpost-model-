"""The control lab's address rules for machines (lab-166, task 7).

A person types an address; the control lab connects to it. These tests pin that only
`http://host:port` is accepted, that a name is resolved once and every address it
resolves to is checked, and that the address kinds the design refuses (link-local and
cloud metadata, multicast, unspecified, broadcast, the control lab's own port on one
of its own addresses) are refused before any connection is made, in every spelling.
No test here uses the network: names are resolved through a patched `getaddrinfo`.
"""

import socket
import threading
import time

import psutil
import pytest

from modellab.fleet import addresses
from modellab.fleet.addresses import Address, ResolvedAddress, parse_address, resolve
from modellab.fleet.errors import FleetError

OWN_PORT = 18_399


# --- Parsing what the person typed ------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "name", "port", "host"),
    [
        ("http://192.168.1.20:8321", "192.168.1.20", 8321, "192.168.1.20:8321"),
        ("http://127.0.0.1:18421", "127.0.0.1", 18421, "127.0.0.1:18421"),
        ("http://127.0.0.1:18421/", "127.0.0.1", 18421, "127.0.0.1:18421"),
        ("  http://Desktop.Local:8321  ", "desktop.local", 8321, "desktop.local:8321"),
        ("HTTP://pi:80", "pi", 80, "pi:80"),
        ("http://[::1]:8321", "::1", 8321, "[::1]:8321"),
        ("http://[FD00::1]:8321", "fd00::1", 8321, "[fd00::1]:8321"),
        ("http://xn--bcher-kva.example:8321", "xn--bcher-kva.example", 8321, "xn--bcher-kva.example:8321"),
        ("http://my-pi-4.home.arpa:65535", "my-pi-4.home.arpa", 65535, "my-pi-4.home.arpa:65535"),
    ],
)
def test_parse_address_cases(text, name, port, host):
    address = parse_address(text)
    assert address == Address(name, port)
    assert address.host == host
    assert address.text == f"http://{host}"


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("", "empty"),
        ("   ", "empty"),
        ("https://192.168.1.20:8321", "https"),
        ("ftp://192.168.1.20:8321", "scheme"),
        ("192.168.1.20:8321", "scheme"),
        ("//192.168.1.20:8321", "scheme"),
        ("http:/192.168.1.20:8321", "scheme"),
        ("http://user:pass@192.168.1.20:8321", "user"),
        ("http://user@192.168.1.20:8321", "user"),
        ("http://192.168.1.20:8321/api", "path"),
        ("http://192.168.1.20:8321//", "path"),
        ("http://192.168.1.20:8321?a=1", "query"),
        ("http://192.168.1.20:8321/?a=1", "query"),
        ("http://192.168.1.20:8321#top", "fragment"),
        ("http://192.168.1.20", "port"),
        ("http://192.168.1.20:", "port"),
        ("http://192.168.1.20:0", "port"),
        ("http://192.168.1.20:65536", "port"),
        ("http://192.168.1.20:08321", "port"),
        ("http://192.168.1.20:+80", "port"),
        ("http://192.168.1.20:8321:1", "name"),
        ("http://::1:8321", "name"),
        ("http://[::1]", "port"),
        ("http://[::1]x:8321", "port"),
        ("http://[fe80::1%en0]:8321", "name"),
        ("http://[not-v6]:8321", "name"),
        ("http://[192.168.1.20]:8321", "name"),
        ("http://:8321", "name"),
        # Numeric IPv4 spellings that the system's resolver would read as an address.
        ("http://2130706433:8321", "ipv4_spelling"),
        ("http://0x7f000001:8321", "ipv4_spelling"),
        ("http://0x7f.0.0.1:8321", "ipv4_spelling"),
        ("http://0177.0.0.1:8321", "ipv4_spelling"),
        ("http://127.1:8321", "ipv4_spelling"),
        ("http://127.0.1:8321", "ipv4_spelling"),
        ("http://127.000.000.001:8321", "ipv4_spelling"),
        ("http://256.1.1.1:8321", "ipv4_spelling"),
        ("http://1.2.3.4.5:8321", "ipv4_spelling"),
        ("http://example.123:8321", "ipv4_spelling"),
        # Names that are not host names.
        ("http://desktop.local.:8321", "trailing_dot"),
        ("http://bücher.example:8321", "name"),
        ("http://ｌａｂ:8321", "name"),
        ("http://under_score:8321", "name"),
        ("http://-pi:8321", "name"),
        ("http://pi-:8321", "name"),
        ("http://a..b:8321", "name"),
        ("http://" + "a" * 64 + ".example:8321", "name"),
        ("http://" + ("a" * 60 + ".") * 4 + "a" * 20 + ":8321", "name"),  # 264 characters: over 253
        ("http://pi\\x:8321", "name"),
        ("http://pi x:8321", "characters"),
        ("http://pi\n:8321", "characters"),
        ("http://pi\x00:8321", "characters"),
        ("http://pi%2e:8321", "name"),
        ("http://" + "a" * 400 + ":8321", "too_long"),
    ],
)
def test_parse_address_refusals(text, problem):
    with pytest.raises(FleetError) as caught:
        parse_address(text)
    assert caught.value.code == "fleet_address"
    assert caught.value.detail["problem"] == problem
    assert caught.value.status == 400


def test_https_refusal_says_not_in_this_release():
    with pytest.raises(FleetError) as caught:
        parse_address("https://192.168.1.20:8321")
    assert "not in this release" in caught.value.message


def test_refusal_never_echoes_what_was_typed():
    secret = "user:" + "ab" * 32 + "@192.168.1.20:8321"
    with pytest.raises(FleetError) as caught:
        parse_address("http://" + secret)
    rendered = caught.value.message + str(caught.value.hint) + repr(caught.value) + str(caught.value.as_body())
    assert "ab" * 32 not in rendered


def test_parse_address_needs_text():
    with pytest.raises(FleetError):
        parse_address(None)  # type: ignore[arg-type]


# --- Resolving and the refused address kinds --------------------------------------------


@pytest.fixture
def no_dns(monkeypatch):
    """Fail the test if anything resolves a name without a patched answer."""

    def refuse(*args, **kwargs):
        raise AssertionError("getaddrinfo was called")

    monkeypatch.setattr(addresses.socket, "getaddrinfo", refuse)


@pytest.fixture
def own_addresses(monkeypatch):
    """This computer's own addresses, fixed so the tests do not depend on the runner."""
    mine = {"own": frozenset({"192.168.1.50", "fd00::50"}), "broadcast": frozenset({"192.168.1.255"})}
    monkeypatch.setattr(addresses, "_own_addresses", lambda: (mine["own"], mine["broadcast"]))
    return mine


def answer_with(monkeypatch, *ips, calls=None):
    def lookup(host, port, family=0, type=0, proto=0, flags=0):
        if calls is not None:
            calls.append((host, port))
        out = []
        for ip in ips:
            if ":" in ip:
                out.append((socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port, 0, 0)))
            else:
                out.append((socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port)))
        return out

    monkeypatch.setattr(addresses.socket, "getaddrinfo", lookup)


@pytest.mark.parametrize(
    ("text", "rule"),
    [
        ("http://169.254.169.254:80", "link_local"),
        ("http://169.254.0.1:8321", "link_local"),
        ("http://[fe80::1]:8321", "link_local"),
        ("http://[febf::1]:8321", "link_local"),
        ("http://[::ffff:169.254.169.254]:80", "link_local"),
        ("http://[::ffff:a9fe:a9fe]:80", "link_local"),
        ("http://[::169.254.169.254]:80", "link_local"),
        ("http://[64:ff9b::169.254.169.254]:80", "link_local"),
        ("http://[2002:a9fe:a9fe::1]:80", "link_local"),
        ("http://[fd00:ec2::254]:80", "cloud_metadata"),
        ("http://[fd20:ce::254]:80", "cloud_metadata"),
        ("http://100.100.100.200:80", "cloud_metadata"),
        ("http://192.0.0.192:80", "cloud_metadata"),
        ("http://224.0.0.1:1", "multicast"),
        ("http://239.255.255.250:1900", "multicast"),
        ("http://[ff02::1]:8321", "multicast"),
        ("http://[::ffff:224.0.0.1]:8321", "multicast"),
        ("http://0.0.0.0:8321", "unspecified"),
        ("http://0.1.2.3:8321", "unspecified"),
        ("http://[::]:8321", "unspecified"),
        ("http://[::ffff:0.0.0.0]:8321", "unspecified"),
        ("http://255.255.255.255:8321", "broadcast"),
        ("http://192.168.1.255:8321", "broadcast"),
        (f"http://127.0.0.1:{OWN_PORT}", "own_port"),
        (f"http://127.8.9.10:{OWN_PORT}", "own_port"),
        (f"http://[::1]:{OWN_PORT}", "own_port"),
        (f"http://[::ffff:127.0.0.1]:{OWN_PORT}", "own_port"),
        (f"http://192.168.1.50:{OWN_PORT}", "own_port"),
        (f"http://[fd00::50]:{OWN_PORT}", "own_port"),
    ],
)
def test_address_rules_refuse(text, rule, no_dns, own_addresses):
    with pytest.raises(FleetError) as caught:
        resolve(parse_address(text), own_port=OWN_PORT)
    assert caught.value.code == "fleet_address_refused"
    assert caught.value.detail["rule"] == rule
    assert caught.value.status == 400


@pytest.mark.parametrize(
    ("text", "ip", "kind"),
    [
        ("http://127.0.0.1:18421", "127.0.0.1", "loopback"),
        ("http://[::1]:18421", "::1", "loopback"),
        ("http://192.168.1.20:8321", "192.168.1.20", "private"),
        ("http://10.0.0.5:8321", "10.0.0.5", "private"),
        ("http://172.16.0.5:8321", "172.16.0.5", "private"),
        ("http://172.32.0.5:8321", "172.32.0.5", "other"),
        ("http://[fd12:3456::1]:8321", "fd12:3456::1", "private"),
        ("http://100.101.102.103:8321", "100.101.102.103", "private"),
        ("http://100.128.0.1:8321", "100.128.0.1", "other"),
        ("http://93.184.216.34:8321", "93.184.216.34", "other"),
        ("http://[2001:db8::1]:8321", "2001:db8::1", "other"),
        # Another lab on this computer, on a port other than this lab's own.
        ("http://192.168.1.50:8321", "192.168.1.50", "private"),
        # IPv4-mapped forms are judged as the IPv4 address they hold.
        ("http://[::ffff:192.168.1.20]:8321", "192.168.1.20", "private"),
    ],
)
def test_address_rules_allow(text, ip, kind, no_dns, own_addresses):
    resolved = resolve(parse_address(text), own_port=OWN_PORT)
    assert resolved == ResolvedAddress(ip=ip, kind=kind, ips=(ip,))


def test_loopback_is_allowed_because_tunnels_and_tests_need_it(no_dns, own_addresses):
    # The design keeps loopback allowed (an SSH tunnel's local end is on it); only this
    # lab's own port is refused there. The fake machine in the tests listens on
    # 127.0.0.1 on an ephemeral port for this reason.
    assert resolve(parse_address("http://127.0.0.1:18421"), own_port=OWN_PORT).kind == "loopback"
    assert resolve(parse_address("http://127.0.0.1:8321"), own_port=OWN_PORT).kind == "loopback"


def test_a_name_that_resolves_to_a_refused_address_is_refused(monkeypatch, own_addresses):
    answer_with(monkeypatch, "169.254.169.254")
    with pytest.raises(FleetError) as caught:
        resolve(parse_address("http://metadata.example:80"), own_port=OWN_PORT)
    assert caught.value.code == "fleet_address_refused"
    assert caught.value.detail["rule"] == "link_local"


def test_every_resolved_address_is_checked_not_only_the_first(monkeypatch, own_addresses):
    answer_with(monkeypatch, "192.168.1.20", "::ffff:169.254.169.254")
    with pytest.raises(FleetError) as caught:
        resolve(parse_address("http://two-faced.example:8321"), own_port=OWN_PORT)
    assert caught.value.detail["rule"] == "link_local"


def test_a_name_resolving_to_this_labs_own_port_is_refused(monkeypatch, own_addresses):
    answer_with(monkeypatch, "127.0.0.1")
    with pytest.raises(FleetError) as caught:
        resolve(parse_address(f"http://localhost:{OWN_PORT}"), own_port=OWN_PORT)
    assert caught.value.detail["rule"] == "own_port"


def test_own_port_is_refused_everywhere_when_own_addresses_cannot_be_read(monkeypatch, no_dns):
    # If the interfaces cannot be listed, any address might be this computer's own, so
    # the own-port rule fails closed rather than open.
    def broken():
        raise psutil.AccessDenied()

    monkeypatch.setattr(addresses.psutil, "net_if_addrs", broken)
    with pytest.raises(FleetError) as caught:
        resolve(parse_address(f"http://192.168.1.20:{OWN_PORT}"), own_port=OWN_PORT)
    assert caught.value.detail["rule"] == "own_port"
    # It does not claim the address is this lab, which it could not tell.
    assert "could not be read" in caught.value.message and "leads to this lab" not in caught.value.message
    assert resolve(parse_address("http://192.168.1.20:8321"), own_port=OWN_PORT).kind == "private"


def test_a_name_is_resolved_once_and_its_addresses_returned_in_order(monkeypatch, own_addresses):
    calls = []
    answer_with(monkeypatch, "::1", "127.0.0.1", "::1", calls=calls)
    resolved = resolve(parse_address("http://localhost:18421"), own_port=OWN_PORT)
    assert calls == [("localhost", 18421)]
    assert resolved == ResolvedAddress(ip="::1", kind="loopback", ips=("::1", "127.0.0.1"))


def test_scope_ids_from_the_resolver_are_dropped_and_still_judged(monkeypatch, own_addresses):
    answer_with(monkeypatch, "fe80::1%en0")
    with pytest.raises(FleetError) as caught:
        resolve(parse_address("http://router.local:80"), own_port=OWN_PORT)
    assert caught.value.detail["rule"] == "link_local"


def test_the_widest_kind_of_several_addresses_is_reported(monkeypatch, own_addresses):
    answer_with(monkeypatch, "192.168.1.20", "93.184.216.34")
    assert resolve(parse_address("http://mixed.example:8321"), own_port=OWN_PORT).kind == "other"


def test_name_not_found_is_unreachable(monkeypatch, own_addresses):
    def lookup(*args, **kwargs):
        raise socket.gaierror(socket.EAI_NONAME, "nodename nor servname provided")

    monkeypatch.setattr(addresses.socket, "getaddrinfo", lookup)
    with pytest.raises(FleetError) as caught:
        resolve(parse_address("http://nowhere.invalid:8321"), own_port=OWN_PORT)
    assert caught.value.code == "fleet_unreachable"
    assert caught.value.detail == {"reason": "name_not_found"}
    assert "nodename" not in caught.value.message


def test_a_resolver_that_hangs_is_cut_off_at_the_deadline(monkeypatch, own_addresses):
    import threading
    import time

    release = threading.Event()

    def lookup(*args, **kwargs):
        release.wait(5)
        return []

    monkeypatch.setattr(addresses.socket, "getaddrinfo", lookup)
    started = time.monotonic()
    try:
        with pytest.raises(FleetError) as caught:
            resolve(parse_address("http://slow.example:8321"), own_port=OWN_PORT, deadline=time.monotonic() + 0.3)
    finally:
        release.set()
    assert time.monotonic() - started < 2
    assert caught.value.detail == {"reason": "timeout"}


def test_a_resolver_answering_nothing_usable_is_name_not_found(monkeypatch, own_addresses):
    answer_with(monkeypatch)
    with pytest.raises(FleetError) as caught:
        resolve(parse_address("http://empty.example:8321"), own_port=OWN_PORT)
    assert caught.value.detail == {"reason": "name_not_found"}


def test_own_addresses_are_read_from_this_computer():
    own, broadcast = addresses._own_addresses()
    assert "127.0.0.1" in own
    assert all("%" not in ip for ip in own)
    assert isinstance(broadcast, frozenset)


# --- A slow name stalls only itself (lab-ryv) -------------------------------------------
#
# The resolver here is a fake `getaddrinfo`: a name starting with "slow" blocks on an
# event until the test releases it, every other name answers at once. No real DNS is
# asked and nothing sleeps; the fixture releases every blocked lookup and joins its
# thread before the test ends, and fails the test if one is left.


class _FakeResolver:
    def __init__(self):
        self.release = threading.Event()
        self.calls: list[str] = []
        self.started = threading.Semaphore(0)

    def __call__(self, host, port, *args, **kwargs):
        self.calls.append(host)
        if host.startswith("slow"):
            self.started.release()
            self.release.wait()
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.30", port))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.20", port))]


@pytest.fixture
def fake_resolver(monkeypatch, own_addresses):
    fake = _FakeResolver()
    monkeypatch.setattr(addresses.socket, "getaddrinfo", fake)
    try:
        yield fake
    finally:
        fake.release.set()
        for thread in threading.enumerate():
            if thread.name.startswith("fleet-resolve"):
                thread.join(timeout=5)
    leftover = [t.name for t in threading.enumerate() if t.name.startswith("fleet-resolve") and t.is_alive()]
    assert leftover == []
    assert addresses._lookups == {}


def _cut_off(text: str, seconds: float = 0.02) -> FleetError:
    with pytest.raises(FleetError) as caught:
        resolve(parse_address(text), own_port=OWN_PORT, deadline=time.monotonic() + seconds)
    return caught.value


def test_a_name_that_hangs_does_not_stall_other_names(fake_resolver):
    # More exchanges with the slow name than the old shared pool had threads (8).
    for _ in range(12):
        assert _cut_off("http://slow.example:8321").detail == {"reason": "timeout"}
    resolved = resolve(parse_address("http://fast.example:8321"), own_port=OWN_PORT, deadline=time.monotonic() + 5)
    assert resolved.ip == "192.168.1.20"
    # The slow name was asked once: later exchanges waited on the lookup still running.
    assert fake_resolver.calls.count("slow.example") == 1


def test_an_exchange_waiting_on_a_running_lookup_gets_its_answer(fake_resolver):
    assert _cut_off("http://slow.example:8321").detail == {"reason": "timeout"}
    answers: list[str] = []
    waiting = threading.Thread(
        target=lambda: answers.append(
            resolve(parse_address("http://slow.example:8321"), own_port=OWN_PORT, deadline=time.monotonic() + 10).ip
        )
    )
    waiting.start()
    fake_resolver.release.set()
    waiting.join(timeout=5)
    assert answers == ["192.168.1.30"]
    assert fake_resolver.calls.count("slow.example") == 1
    # A finished lookup is not kept: the next exchange asks the resolver again.
    resolve(parse_address("http://slow.example:8321"), own_port=OWN_PORT)
    assert fake_resolver.calls.count("slow.example") == 2


def test_too_many_names_hanging_at_once_refuse_a_new_name_at_once(fake_resolver, monkeypatch):
    monkeypatch.setattr(addresses, "MAX_LOOKUPS_IN_FLIGHT", 3)
    for n in range(3):
        _cut_off(f"http://slow{n}.example:8321")
    started = time.monotonic()
    refused = _cut_off("http://slow9.example:8321", seconds=5)
    assert time.monotonic() - started < 1
    # Never tried, so not "took too long": the lab's own limit, and the machine was not asked.
    assert refused.code == "fleet_busy_here" and refused.status == 503
    assert refused.detail == {"waiting_on": "names", "limit": 3}
    assert "slow9.example" not in fake_resolver.calls
    # A name already being looked up still waits on its own lookup.
    _cut_off("http://slow0.example:8321")
    assert fake_resolver.calls.count("slow0.example") == 1


def test_a_lookup_whose_thread_cannot_start_frees_its_place(fake_resolver, monkeypatch):
    def refuse(self):
        raise RuntimeError("can't start new thread")
    monkeypatch.setattr(addresses.threading.Thread, "start", refuse)
    with pytest.raises(RuntimeError):
        resolve(parse_address("http://fast.example:8321"), own_port=OWN_PORT, deadline=time.monotonic() + 1)
    assert addresses._lookups == {}
