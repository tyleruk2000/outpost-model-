"""The garden tools' runs, pinned byte for byte (lab-lsz.7 phase 4).

The runner gained a tool backend interface so an MCP server's tools can be a second
backend. The garden tools are the first backend, and nothing about their runs may change:
these hashes were taken from a scripted run before the interface was added, of every
saved request and reply and of the saved record with its ids and times taken out.
"""

import hashlib
import json

import pytest

from test_agents import agents, plants_script, reply, start  # noqa: F401 - the fixture is used by name

# Taken on 26 December 2026 on `main` at 4641e0fb, before the backend interface existed.
GOLDEN = {
    "tool_loop": {
        "requests": {1: "01047232610247683e306a6fd7f57e3e324bfbe06b50935f2aa9b75629a91bbf",
                     2: "ba39ce649cff39bf72dfbb3d533341ebfd71dcae1eb6e6bef93759c088ab7df9",
                     3: "241e4eecaf5ee74c6f42d117714ab92ad7fb88f67e42c2a6908526d1848c215b"},
        "responses": {1: "6e31d763dde6b592e94e595d1dc293d4ad2c9ed973fc51a413024418e85398df",
                      2: "d57348726484dab70b41d8baed3ef174ae80c705a6d7bfabb8ead6f16fc745df",
                      3: "5fef36df8dc5ea58b4ffb33ac0e220a8cb9ae65a5f72d744f1e728d96cbe6529"},
        "record": "eb6acf68ef446826b008610c3cc4107dc52be2e04b745396ee4b3728e34783c2",
    },
    "fixed": {
        "requests": {1: "69bfe85c84d5a9978266b825a1b26a1382c72ec8516798d420f84884bbc7ff80"},
        "responses": {1: "dc9385b5fcda6f42acfbe2ee3eb447cc54353e75c2f02223b777b4f6ba241891"},
        "record": "9d2e9596c9dac102e1b487bde7821a426cea05e83b7f56fce5cde2a19795ad70",
    },
}

VOLATILE = {"id", "group", "created_at", "started_ms", "ended_ms", "wall_ms", "at_ms"}


def _stable(value):
    """The record without the fields that differ on every run (ids and the lab's clock)."""
    if isinstance(value, dict):
        return {k: _stable(v) for k, v in value.items() if k not in VOLATILE}
    if isinstance(value, list):
        return [_stable(v) for v in value]
    return value


def _digests(lab, record):
    out = {"requests": {}, "responses": {}}
    for call in record["calls"]:
        n = call["n"]
        for side, key in (("request", "requests"), ("response", "responses")):
            raw = lab.client.get(f"/api/agents/runs/{record['id']}/calls/{n}/{side}").content
            out[key][n] = hashlib.sha256(raw).hexdigest()
    stable = json.dumps(_stable(record), sort_keys=True, ensure_ascii=False).encode()
    out["record"] = hashlib.sha256(stable).hexdigest()
    return out


@pytest.mark.parametrize("over", list(GOLDEN), ids=lambda over: over)
def test_a_garden_run_is_saved_exactly_as_before(agents, over):  # noqa: F811
    lab, fake = agents
    fake.script = plants_script if over == "tool_loop" else (lambda body: reply("Altogether 42 litres a day."))
    _, [record] = start(lab, **({} if over == "tool_loop" else {"task_id": "water-needed", "pattern": "fixed"}))
    got = _digests(lab, record)
    assert got == GOLDEN[over]
