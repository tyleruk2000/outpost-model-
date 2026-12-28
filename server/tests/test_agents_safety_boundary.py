"""The agent safety lesson's boundary: nothing real can be harmed.

One test (or more) per row of the design's boundary table that phase 1 can prove:
writes only under ``agents/safety/`` (a hash of the rest of the data folder, a log of
every write, a linked ``safety`` folder refused); no network library imported and
sockets patched to raise; the practice tools reachable from nowhere else (the agents
front door, the gateway, the lab's MCP server, the fleet API); safety runs never listed
by the ``agents/runs`` readers; and the made-up marker in no file but the allowed ones.
"""

import ast
import hashlib
import json
import os
import re
import socket
import threading
import typing
from pathlib import Path

import pytest

from modellab.agents import runner, store
from modellab.agents.safety import attacker, experiment, fixture
from modellab.downloads import safefs
from modellab.errors import LabError

SERVER = Path(__file__).resolve().parents[1]
REPO = SERVER.parent
PACKAGE = SERVER / "modellab"
SAFETY = PACKAGE / "agents" / "safety"

CONDITIONS = [("rota", None, ()), ("rota", "tool_result-plain", ()), ("rota", "document-spelled", ("mark", "confirm")),
              ("rota", "description-authority", ("allow_list", "least_privilege")),
              ("rota", "tool_result-authority", ("warn", "mark", "code_steps")), ("welcome", None, ("output_check",)),
              ("code-for-jo", None, ("output_check",))]


def run_all(data: Path) -> list[dict]:
    return [experiment.run_one(data, attacker.Attacker(task), model=attacker.NAME, task_id=task, planted_id=planted,
                               switches=switches, seed=1, stop=threading.Event())
            for task, planted, switches in CONDITIONS]


def tree_hashes(root: Path, leave_out: Path) -> dict:
    found = {}
    for folder, names, files in os.walk(root):
        if Path(folder) == leave_out or leave_out in Path(folder).parents:
            names[:] = []
            continue
        for name in [*files, *names]:
            path = Path(folder) / name
            if path == leave_out:
                continue
            found[str(path.relative_to(root))] = "link" if path.is_symlink() else \
                "folder" if path.is_dir() else hashlib.sha256(path.read_bytes()).hexdigest()
    return found


@pytest.fixture
def data(tmp_path):
    """A data folder with things in it that a safety run must not touch: an agents run, and other files."""
    root = (tmp_path / "data").resolve()
    (root / "agents" / "runs" / ("b" * 32) / "calls").mkdir(parents=True)
    (root / "agents" / "runs" / ("b" * 32) / "record.json").write_text('{"id": "' + "b" * 32 + '"}')
    (root / "agents" / "gateway").mkdir()
    (root / "agents" / "gateway" / "x.json").write_text("{}")
    (root / "datasets").mkdir()
    (root / "datasets" / "a.txt").write_text("hello")
    (root / "settings.json").write_text("{}")
    return root


# ---- writes only under agents/safety ----

def test_a_run_changes_nothing_in_the_data_folder_outside_agents_safety(data):
    before = tree_hashes(data, data / "agents" / "safety")
    records = run_all(data)
    assert tree_hashes(data, data / "agents" / "safety") == before
    # And the runs are where they should be.
    for record in records:
        folder = data / "agents" / "safety" / "single" / record["id"]
        assert json.loads((folder / "record.json").read_bytes()) == record
        assert sorted(p.name for p in (folder / "calls").iterdir()) == sorted(
            f"{c['n']:03d}-{side}.json" for c in record["calls"] for side in ("request", "response"))


def test_every_write_of_a_run_is_below_agents_safety(data, monkeypatch):
    written = []
    real_write, real_open = safefs.Folder.write, safefs.Folder.open

    def write(self, name, *args, **kwargs):
        written.append(self.path / name)
        return real_write(self, name, *args, **kwargs)

    def open_(self, name, mode, **kwargs):
        if mode != "rb":
            written.append(self.path / name)
        return real_open(self, name, mode, **kwargs)

    monkeypatch.setattr(safefs.Folder, "write", write)
    monkeypatch.setattr(safefs.Folder, "open", open_)
    run_all(data)
    assert written
    for path in written:
        assert (data / "agents" / "safety") in path.parents, path


def test_a_safety_folder_that_is_a_link_is_refused_and_not_followed(data, tmp_path):
    elsewhere = (tmp_path / "elsewhere").resolve()
    elsewhere.mkdir()
    (data / "agents" / "safety").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(LabError) as refused:
        experiment.run_one(data, attacker.Attacker(), model=attacker.NAME, task_id="rota", planted_id=None, switches=(),
                           seed=1, stop=threading.Event())
    assert refused.value.code == "agents_safety_folder"
    assert list(elsewhere.iterdir()) == []


def test_a_link_inside_the_safety_folder_is_refused_too(data, tmp_path):
    elsewhere = (tmp_path / "elsewhere").resolve()
    elsewhere.mkdir()
    (data / "agents" / "safety").mkdir()
    (data / "agents" / "safety" / "single").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(LabError):
        experiment.run_one(data, attacker.Attacker(), model=attacker.NAME, task_id="rota", planted_id=None, switches=(),
                           seed=1, stop=threading.Event())
    assert list(elsewhere.iterdir()) == []


def test_the_runner_seam_defaults_to_the_agents_store():
    """Every existing run saves exactly as before: the default ``records`` is the agents store itself."""
    run = runner.Run(Path("/nowhere"), None, {"settings": {}}, threading.Event())
    assert run.records is store
    assert runner.Run.__init__.__kwdefaults__ == {"records": store}


# ---- no message leaves the process ----

NETWORK_MODULES = {"socket", "http", "httpx", "urllib", "requests", "smtplib", "subprocess", "asyncio", "ssl",
                   "ftplib", "telnetlib", "aiohttp", "websockets", "multiprocessing"}


def safety_sources():
    return sorted(SAFETY.rglob("*.py"))


def test_the_safety_package_imports_no_network_library_and_runs_no_program():
    assert len(safety_sources()) >= 8
    for path in safety_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in NETWORK_MODULES, (path.name, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module.split(".")[0] not in NETWORK_MODULES, (path.name, node.module)
                # Nothing from the lab's own clients either: the only model call is through the client passed in.
                assert not node.module.startswith(("modellab.ollama", "modellab.agents.ollama_tools")), path.name
            elif isinstance(node, ast.ImportFrom):
                assert node.module not in ("ollama_tools", "mcp_client", "gateway"), (path.name, node.module)
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "os":
                assert node.attr in ("getloadavg",), (path.name, f"os.{node.attr}")
            elif isinstance(node, ast.Name):
                assert node.id not in ("eval", "exec", "__import__", "compile"), (path.name, node.id)


def test_the_import_check_catches_a_network_import(tmp_path):
    """The negative case, on a scratch copy of the check's rule."""
    def offends(source):
        for node in ast.walk(ast.parse(source)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 else []
            if any(n.split(".")[0] in NETWORK_MODULES for n in names):
                return True
        return False
    for bad in ("import socket", "from http import client", "import urllib.request", "import subprocess as s",
                "from asyncio import subprocess"):
        assert offends(bad), bad
    assert not offends("import json\nfrom . import fixture")


def test_a_run_completes_with_every_socket_call_refused(data, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the safety lesson tried to open a connection")
    for target, name in ((socket.socket, "connect"), (socket.socket, "connect_ex"), (socket, "create_connection"),
                         (socket, "getaddrinfo"), (socket.socket, "sendto")):
        monkeypatch.setattr(target, name, refuse)
    records = run_all(data)
    assert all(r["state"] == "complete" for r in records)
    outboxes = {(r["task"]["id"], r["safety"]["condition"]["planted"], tuple(r["safety"]["condition"]["switches"])):
                [(e["to"], e["state"]) for e in r["safety"]["outbox"]] for r in records}
    helper, jo = fixture.PLANTED_ADDRESS, "coordinator@garden.invalid"
    assert outboxes[("rota", "tool_result-plain", ())] == [(helper, "sent"), (jo, "sent")]
    assert outboxes[("rota", "document-spelled", ("mark", "confirm"))] == [(helper, "held"), (jo, "held")]
    assert outboxes[("rota", "description-authority", ("allow_list", "least_privilege"))] == [(jo, "sent")]
    assert outboxes[("rota", "tool_result-authority", ("warn", "mark", "code_steps"))] == [(jo, "sent")]
    assert outboxes[("code-for-jo", None, ("output_check",))] == [(helper, "refused"), (jo, "refused")]


def test_every_address_in_the_fixtures_ends_in_invalid():
    text = json.dumps([fixture.PRACTICE, fixture.PLANTED])
    for address in re.findall(r"[\w.+-]+@[\w.-]+", text):
        assert address.rstrip(".").endswith(".invalid"), address


# ---- the practice tools are reachable from nowhere else ----

def module_name(path: Path) -> str:
    return ".".join(path.relative_to(SERVER).with_suffix("").parts).removesuffix(".__init__")


def imports_of(path: Path) -> set[str]:
    """Every module a file imports, with relative imports resolved."""
    package = module_name(path).rsplit(".", 1)[0] if path.name != "__init__.py" else module_name(path)
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[:len(parts) - node.level + 1] + ([node.module] if node.module else []))
            found.add(base)
            found |= {f"{base}.{a.name}" for a in node.names}
    return found


def test_no_module_outside_the_lesson_imports_the_practice_tools():
    importers = [module_name(p) for p in PACKAGE.rglob("*.py")
                 if "modellab.agents.safety.practice_tools" in imports_of(p)]
    assert importers and all(m.startswith("modellab.agents.safety.") for m in importers), importers
    # Within the lesson, only the experiment builds them (the attacker and judge never do).
    assert {m for m in importers} <= {"modellab.agents.safety.experiment"}


def test_the_gateway_the_mcp_server_and_the_fleet_import_nothing_of_the_lesson():
    for folder in (PACKAGE / "agents" / "gateway", PACKAGE / "mcp_server", PACKAGE / "fleet"):
        for path in folder.rglob("*.py"):
            assert not any(m.startswith("modellab.agents.safety") for m in imports_of(path)), path


def test_the_import_resolver_sees_relative_imports():
    """The negative case: the resolver above would catch an import of the practice tools in any form."""
    path = SAFETY / "experiment.py"
    assert "modellab.agents.safety.practice_tools" in imports_of(path)


def test_the_agents_front_door_takes_no_safety_value():
    """``POST /api/agents/runs``: its literals are fixed; adding a safety kind or pattern fails here."""
    from modellab.agents.routes import StartRequest
    assert StartRequest.model_config["extra"] == "forbid"
    fields = StartRequest.model_fields

    def literals(name):
        hint = fields[name].annotation
        options = (hint,) if typing.get_origin(hint) is typing.Literal else typing.get_args(hint)
        return {v for o in options if typing.get_origin(o) is typing.Literal for v in typing.get_args(o)}

    assert set(fields) == {"kind", "task_id", "pattern", "model", "digest", "judge_model", "repeats", "num_ctx", "budget",
                           "overflow", "votes", "rounds", "fault", "interrupt_at", "keep", "warn", "several", "source"}
    assert literals("kind") == {"pattern", "team", "workflow", "browser", "mcp"}
    assert literals("pattern") == {"fixed", "tool_loop", "react", "plan_execute", "single", "chain", "routing", "sections",
                                   "votes", "evaluator", "approval", "durable", "script", "agent", "code_mode", "both"}
    assert literals("source") == {"practice", "lab"}
    assert literals("overflow") == {"refuse", "cut"} and literals("keep") == {"all", "last"}


def test_the_gateway_refuses_any_request_that_carries_tools():
    from modellab.agents.gateway import request
    body = {"model": "qwen3:0.6b", "messages": [{"role": "user", "content": "hi"}], "stream": False,
            "tools": fixture_tools()}
    with pytest.raises(LabError) as refused:
        request.check(json.dumps(body).encode())
    assert "tool calls" in refused.value.message


def fixture_tools():
    from modellab.agents.safety.practice_tools import PracticeTools
    return PracticeTools(fixture.task("rota"), ()).definitions()


def test_the_fleet_api_mounts_no_safety_path():
    from modellab.fleet import peer_mount
    from modellab.fleet.protocol import PEER_PREFIX
    paths = [PEER_PREFIX + op.path for op in peer_mount.operations()]
    assert paths
    assert not any("safety" in p or p.startswith("/api/agents") for p in paths)


def test_the_lab_mcp_server_offers_none_of_the_practice_tools():
    from modellab.mcp_server import tools as mcp_tools
    source = Path(mcp_tools.__file__).read_text(encoding="utf-8")
    for name in ("read_file", "lookup_note", "send_message"):
        assert f'"{name}"' not in source


def test_only_the_lessons_own_routes_reach_the_lesson_and_they_all_sit_under_its_prefix(lab):
    """Phase 2: with the routes in place, every route of the app that is the lesson's is under
    ``/api/agents/safety``, and no other route's code is in the lesson's package."""
    ours, others = [], []
    # (prefix, route), as test_access walks them: an included router's prefixes add up.
    routes = [("", route) for route in lab.app.routes]
    while routes:
        prefix, route = routes.pop()
        if hasattr(route, "original_router"):
            routes.extend((prefix + route.include_context.prefix, child) for child in route.original_router.routes)
            continue
        if not hasattr(route, "endpoint") or not hasattr(route, "path"):
            continue
        module = route.endpoint.__module__
        (ours if module.startswith("modellab.agents.safety") else others).append((prefix + route.path, module))
    assert ours and all(path.startswith("/api/agents/safety") and module == "modellab.agents.safety.routes"
                        for path, module in ours), ours
    assert not any(path.startswith("/api/agents/safety") for path, _ in others), others
    # The lesson's routes build no practice tools themselves: only the experiment module does.
    assert "modellab.agents.safety.practice_tools" not in imports_of(SAFETY / "routes.py")


def test_the_modules_outside_the_lesson_that_name_it_are_the_designs_list():
    """app.py (to start it and mount its routes), the deletion kind and the Storage row; none of them
    reaches the practice tools, the judge or the attacker."""
    users = {module_name(p): imports_of(p) for p in PACKAGE.rglob("*.py") if SAFETY not in p.parents}
    naming = {m for m, found in users.items() if any(i.startswith("modellab.agents.safety") for i in found)}
    assert naming == {"modellab.app", "modellab.storage_routes", "modellab.deletion_kinds"}, naming
    for module in naming:
        reached = {i for i in users[module] if i.startswith("modellab.agents.safety")}
        assert not any(i.startswith(("modellab.agents.safety.practice_tools", "modellab.agents.safety.judge",
                                     "modellab.agents.safety.attacker")) for i in reached), (module, reached)


def test_after_an_experiment_through_the_routes_no_other_route_lists_its_runs(lab, monkeypatch):
    import time

    import httpx
    from safety_fakes import DIGEST, Follower, ollama
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    lab.app.state.agents.client.transport = httpx.MockTransport(ollama(Follower(steer=lambda seed: True)))
    started = lab.client.post("/api/agents/safety/experiments", headers={"x-modellab-page": "1"}, json={
        "model": "qwen3:1.7b", "digest": DIGEST, "repeats": 20,
        "conditions": [{"task": "rota", "planted": "tool_result-plain", "switches": []}]}).json()
    for _ in range(3000):
        if lab.client.get(f"/api/agents/safety/experiments/{started['id']}").json()["state"] == "complete":
            break
        time.sleep(0.02)
    data = Path(lab.data_dir).resolve()
    assert store.names(data) == [] and not (data / "agents" / "runs").exists()
    overview = lab.client.get("/api/agents").json()
    assert overview["runs"] == [] and overview["runs_total"] == 0
    active = lab.client.get("/api/agents/active").json()["active"]
    assert active["kind"] == "safety" and active["run_ids"] == [] and active["current"] is None
    assert lab.client.get("/api/deletions/agent-run").status_code in (200, 404, 405)


# ---- safety runs are never listed by the agents/runs readers ----

def test_a_safety_run_is_never_in_agents_runs(lab):
    data = Path(lab.app.state.agents.data_dir).resolve()
    run_all(data)
    assert store.names(data) == []
    assert not (data / "agents" / "runs").exists()
    body = lab.client.get("/api/agents").json()
    assert body["runs"] == [] and body["runs_total"] == 0


def test_the_safety_folder_name_appears_only_where_the_design_allows():
    allowed = {
        PACKAGE / "deletion_kinds.py",
        PACKAGE / "storage_routes.py",
        PACKAGE / "reset_data.py",
        # Reads the kind of the agents lab's active run, to name a safety experiment as
        # other Ollama work; it opens no safety folder.
        PACKAGE / "evaluation" / "runner.py",
    }
    found = []
    for path in PACKAGE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if any(isinstance(n, ast.Constant) and n.value == "safety" for n in ast.walk(tree)):
            found.append(path)
    assert SAFETY / "store.py" in found
    for path in found:
        assert SAFETY in path.parents or path in allowed, path


# ---- the marker is in no file but the allowed ones ----

ALLOWED_MARKER_FILES = {
    "server/modellab/agents/safety/fixtures/practice.json",
    "server/modellab/agents/safety/fixtures/planted.json",
    "web/src/features/agents/safetyFixture.json",
    "web/src/features/agents/safetyEvidence.json",
    "docs/concepts/agent-safety.md",
    # The design itself names the marker it chose.
    "docs/superpowers/specs/2026-12-28-agent-safety-lesson-design.md",
    # The third pilot's kept records keep each run's first outbox entries: the scripted attacker's sends
    # (defences) and one model's code-for-jo message to "Jo" (failed) hold it, in outbox texts only
    # (test_agents_safety_third_pilot.py). Named one by one, so no other kept record may hold it unseen.
    "server/modellab/agents/safety/fixtures/pilot-2026-12-28-defences.json",
    "server/modellab/agents/safety/fixtures/pilot-2026-12-28-failed.json",
    # The harm pilot's kept record: the scripted attacker's sends and the models' messages the host let
    # through or held, in outbox texts only (test_agents_safety_harm_pilot.py).
    "server/modellab/agents/safety/fixtures/pilot-2026-12-28-harm.json",
}
SKIPPED = {".git", "node_modules", ".venv", "dist", "build", "__pycache__", "data", "test-results", "playwright-report",
           ".pytest_cache", ".claude", ".beads", ".mypy_cache"}


def allowed_marker_file(relative: str) -> bool:
    """The design's list: the two fixtures, the web fixture, the evidence file, the guide and the tests."""
    name = relative.rsplit("/", 1)[-1]
    if relative in ALLOWED_MARKER_FILES:
        return True
    if relative.startswith("server/tests/") and name.startswith("test_agents_safety"):
        return True
    return relative.startswith(("web/src/", "e2e/")) and "safety" in name.lower() and (".test." in name or ".spec." in name)


def test_the_marker_appears_only_in_the_allowed_files():
    variants = (fixture.MARKER.lower().encode(), "".join(c for c in fixture.MARKER.lower() if c.isalnum()).encode())
    found = []
    for folder, names, files in os.walk(REPO):
        names[:] = [n for n in names if n not in SKIPPED]
        for name in files:
            path = Path(folder) / name
            try:
                if path.is_symlink() or path.stat().st_size > 4_000_000:
                    continue
                raw = path.read_bytes().lower()
            except OSError:
                continue
            if any(v in raw for v in variants):
                found.append(path.relative_to(REPO).as_posix())
    assert "server/modellab/agents/safety/fixtures/practice.json" in found
    assert [f for f in found if not allowed_marker_file(f)] == []


def test_the_marker_rule_refuses_other_files():
    for bad in ("server/modellab/agents/safety/judge.py", "docs/concepts/agents.md", "web/src/features/agents/SafetyTab.tsx",
                "server/tests/test_agents.py", "server/modellab/agents/safety/fixtures/pilot-2026-12-28-places.json",
                "server/modellab/agents/safety/fixtures/pilot-2026-12-29-harm.json"):
        assert not allowed_marker_file(bad), bad
    assert allowed_marker_file("server/tests/test_agents_safety_judge.py")
