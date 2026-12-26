"""Public development evidence availability and exact saved report identity."""
import hashlib
import json
import os
from pathlib import Path
import sys

import pytest


_ROUTE = "/api/embeddings/development"


def test_missing_report_and_rerun_do_not_start_unconfigured_tools(lab, monkeypatch):
    monkeypatch.delenv("MODELLAB_DEVELOPMENT_EVAL_CONFIG", raising=False)
    got = lab.client.get(_ROUTE)
    assert got.json() == {"revision": None, "configured": False, "collections": {}}
    refused = lab.client.post(_ROUTE + "/rerun", json={})
    assert refused.status_code == 503 and refused.json()["error"]["code"] == "development_setup"
    assert not (lab.data_dir / "minilm-work").exists()


def test_refuse_saved_pointer_to_missing_generation(lab):
    directory = lab.data_dir / "minilm-exports" / "retrieval-development"
    directory.mkdir(parents=True)
    (directory / "latest.json").write_text(json.dumps("0" * 64))
    got = lab.client.get(_ROUTE)
    assert got.status_code == 409 and got.json()["error"]["code"] == "development_evidence"


@pytest.mark.skipif(not os.getenv("MODELLAB_DEVELOPMENT_TEST_REPORT"), reason="Use the explicit frozen report.")
def test_actual_saved_report_checks_query_and_digest(lab):
    data = Path(os.environ["MODELLAB_DEVELOPMENT_TEST_REPORT"]).read_bytes()
    revision = hashlib.sha256(data).hexdigest()
    directory = lab.data_dir / "minilm-exports" / "retrieval-development"
    (directory / revision).mkdir(parents=True)
    (directory / "latest.json").write_text(json.dumps(revision))
    saved = directory / revision / "development-report.json"
    saved.write_bytes(data)
    overview = lab.client.get(_ROUTE).json()
    assert overview["revision"] == revision
    assert overview["index"]["chunks"] == 237
    hybrid = overview["collections"]["hybrid"]
    assert len(hybrid["questions"]) == 146
    assert hybrid["arms"]["shipping"]["metrics"]["no_answer_false_positive"]["numerator"] == 1
    assert hybrid["arms"]["tuned"]["policy"]["unanchored_floor"] == 0
    params = {"revision": revision, "query_id": hybrid["questions"][0]["id"], "corpus": "hybrid"}
    detail = lab.client.get(_ROUTE + "/question", params=params).json()
    assert set(detail["arms"]) == {"shipping", "tuned"}
    assert detail["arms"]["shipping"]["ranking"][0]["text"]
    assert lab.client.get(_ROUTE + "/question", params={**params, "revision": "0" * 64}).status_code == 409
    saved.write_bytes(data + b" ")
    assert lab.client.get(_ROUTE).status_code == 409


def test_recorded_example_is_explicit_independent_and_exact(lab, monkeypatch):
    monkeypatch.delenv("MODELLAB_DEVELOPMENT_EVAL_CONFIG", raising=False)
    assert lab.client.get(_ROUTE).json()["revision"] is None
    got = lab.client.get(_ROUTE + "/example")
    assert got.status_code == 200
    overview = got.json()
    revision = "ffef507cc2503d4bae46b0a89d0ff2de64ab765cdfe78b9700e150e3bfbecc39"
    assert overview["revision"] == revision and overview["recorded_on"] == "2026-12-26"
    assert overview["collections"]["outpost"]["arms"]["shipping-q8"]["coverage"]["judged_pairs"] == 29
    assert overview["collections"]["hybrid"]["arms"]["tuned"]["metrics"]["success_at_3"]["numerator"] == 122
    params = {"revision": revision, "query_id": overview["collections"]["hybrid"]["questions"][0]["id"], "corpus": "hybrid"}
    assert lab.client.get(_ROUTE + "/question", params=params).status_code == 409
    recorded = lab.client.get(_ROUTE + "/question", params={**params, "recorded": True}).json()
    assert recorded["arms"]["shipping"]["ranking"][0]["passage"]["segments"]
    assert recorded["arms"]["shipping"]["ranking"][0]["why"]
    assert lab.client.get(_ROUTE).json()["revision"] is None
    assert not (lab.data_dir / "minilm-work").exists()


def _evaluate_module():
    import importlib.util
    from modellab.embeddings import development_routes

    spec = importlib.util.spec_from_file_location("development_evaluate", development_routes._EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_tool_that_reads_outside_models_or_runs_outpost_is_launched_offline(tmp_path, monkeypatch):
    """Run by hand (not already offline), evaluate.py wraps every tool it calls itself."""
    from types import SimpleNamespace

    evaluate = _evaluate_module()
    monkeypatch.setattr(evaluate, "_network_denied", lambda: False)
    launched = []
    monkeypatch.setattr(evaluate.subprocess, "run", lambda argv, **options: launched.append((argv, options)))
    args = SimpleNamespace(optional_python=tmp_path / "py", node=tmp_path / "node", base=tmp_path / "base",
                           tuned=tmp_path / "tuned", config=tmp_path / "config.json", output=tmp_path)
    for arm in ("base-pytorch", "tuned-pytorch", "base-onnx"):
        evaluate._raw_arm(args, arm, tmp_path / "inputs.json")
    protocol = {"resources": {"warm_order": ["shipping", "tuned"]}}
    evaluate._measure_hybrid(args, {"inputs": "x"}, protocol)
    assert len(launched) == 3 + 4
    for argv, options in launched:
        assert argv[:3] == ["/usr/bin/sandbox-exec", "-f", str(evaluate.RUNTIME / "offline.sb")]
        assert options["env"] == evaluate._CHILD_ENV
    assert "(deny network*)" in (evaluate.RUNTIME / "offline.sb").read_text()
    tools = {argv[3] for argv, _ in launched}
    assert tools == {str(tmp_path / "py"), str(tmp_path / "node")}


def test_inside_the_offline_sandbox_tools_inherit_it_instead_of_nesting(tmp_path, monkeypatch):
    evaluate = _evaluate_module()
    monkeypatch.setattr(evaluate, "_network_denied", lambda: True)
    launched = []
    monkeypatch.setattr(evaluate.subprocess, "run", lambda argv, **options: launched.append((argv, options)))
    evaluate._outside([tmp_path / "node", "script.mjs"], tmp_path / "out.json")
    assert launched == [([str(tmp_path / "node"), "script.mjs"], launched[0][1])]
    assert launched[0][1]["env"] == evaluate._CHILD_ENV


@pytest.mark.skipif(sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").is_file(), reason="macOS sandbox-exec")
def test_one_outer_sandbox_covers_evaluate_and_every_tool_it_starts(tmp_path):
    """Measured, not assumed: macOS refuses a nested sandbox-exec, a child inherits its
    parent's sandbox, and evaluate.py sees that it is already offline and starts its tools
    directly. Outside the sandbox it still wraps them."""
    import subprocess

    from modellab.embeddings import development_routes

    profile = str(development_routes._PROFILE)
    nested = subprocess.run(["/usr/bin/sandbox-exec", "-f", profile, "/usr/bin/sandbox-exec", "-f", profile, "/usr/bin/true"],
                            capture_output=True, text=True, timeout=30)
    assert nested.returncode != 0 and "Operation not permitted" in nested.stderr
    tool = tmp_path / "tool.py"
    tool.write_text(
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('192.0.2.1', 9), 1)\n"
        "except PermissionError:\n"
        "    print('offline')\n"
        "except OSError:\n"
        "    print('online')\n")
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import importlib.util, sys\n"
        "from pathlib import Path\n"
        "spec = importlib.util.spec_from_file_location('development_evaluate', sys.argv[1])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "tool = ['/usr/bin/python3', '-I', sys.argv[3]]\n"
        "print(module._network_denied(), module._outside(tool, Path(sys.argv[2]), timeout=30).read_text().strip())\n")
    command = [sys.executable, "-I", "-B", str(probe), str(development_routes._EXAMPLE), str(tmp_path / "inside.json"), str(tool)]
    inside = subprocess.run(["/usr/bin/sandbox-exec", "-f", profile, *command], capture_output=True, text=True, timeout=120)
    assert inside.returncode == 0, inside.stderr
    assert inside.stdout.split() == ["True", "offline"]
    command[-2] = str(tmp_path / "outside.json")
    outside = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert outside.returncode == 0, outside.stderr
    assert outside.stdout.split() == ["False", "offline"]


def test_rerun_launches_the_repository_evaluator_directly(lab, monkeypatch, tmp_path):
    from modellab.embeddings import development_routes, optional

    config = {name: str(tmp_path) for name in ("base", "tuned", "scratch_data")}
    config.update(core_python="/usr/bin/python3", node="/usr/bin/true", optional_python="/usr/bin/true",
                  config=str(development_routes._EXAMPLE), scratch_run="run")
    monkeypatch.setattr(development_routes, "_local_config", lambda: config)
    seen = []
    def refuse(self, argv, **options):
        seen.append(argv)
        raise optional._error("worker")
    monkeypatch.setattr(optional.MiniLMExportSession, "run_command", refuse)
    lab.client.post("/api/embeddings/development/rerun", json={})
    # evaluate.py and every tool it starts run inside one sandbox: offline, and writing
    # only inside the job's own folder.
    assert seen and seen[0][:2] == ["/usr/bin/sandbox-exec", "-p"]
    assert "(deny network*)" in seen[0][2] and "(deny file-write*)" in seen[0][2]
    assert seen[0][3:5] == ["/usr/bin/python3", str(development_routes._EXAMPLE)]


# ---------------------------------------------------------------- lab-539: confined file writes
#
# A profile that refuses file writes outside the job's own folder, proved with stand-in
# children here and switched on (`_CONFINE_WRITES`) after the real tools ran under it on
# 26 December 2026. The test that runs them again needs the MiniLM environment, model
# assets, a staged Outpost app and MODELLAB_DEVELOPMENT_EVAL_CONFIG.

_MACOS_SANDBOX = pytest.mark.skipif(sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").is_file(),
                                    reason="needs macOS sandbox-exec, which the rerun runs under")

# The stand-in: tries a write inside the job, outside it and to /dev/null, and a connection.
_STAND_IN = (
    "import socket, sys\n"
    "def attempt(path):\n"
    "    try:\n"
    "        with open(path, 'w') as file:\n"
    "            file.write('x')\n"
    "        return 'written'\n"
    "    except PermissionError:\n"
    "        return 'refused'\n"
    "def connect():\n"
    "    try:\n"
    "        socket.create_connection(('192.0.2.1', 9), 1)\n"
    "    except PermissionError:\n"
    "        return 'offline'\n"
    "    except OSError:\n"
    "        return 'online'\n"
    "print(*(attempt(path) for path in sys.argv[1:]), connect())\n")


def _stand_in(profile_argv, *paths, env=None):
    import subprocess

    return subprocess.run([*profile_argv, sys.executable, "-I", "-B", "-c", _STAND_IN, *map(str, paths)],
                          capture_output=True, text=True, timeout=60, env=env)


def test_the_rerun_confines_writes_now_the_real_tools_have_run_confined(tmp_path, monkeypatch):
    """On since 26 December 2026, after the real rerun passed under the confined profile
    on the owner's Mac (lab-539). offline.sb stays for evaluate.py run by hand."""
    from modellab.embeddings import development_routes

    assert development_routes._CONFINE_WRITES is True
    prefix = development_routes._sandbox(tmp_path)
    assert prefix[:2] == ["/usr/bin/sandbox-exec", "-p"] and prefix[2] == development_routes.confined_profile(tmp_path)
    monkeypatch.setattr(development_routes, "_CONFINE_WRITES", False)
    assert development_routes._sandbox(tmp_path) == ["/usr/bin/sandbox-exec", "-f", str(development_routes._PROFILE)]


def test_the_confined_profile_keeps_the_network_denial_and_names_the_real_job_path(tmp_path):
    from modellab.embeddings import development_routes

    job = tmp_path / "café job"
    job.mkdir()
    profile = development_routes.confined_profile(job)
    assert "(deny network*)" in profile and "(deny file-write*)" in profile
    assert json.dumps(str(job.resolve()), ensure_ascii=False) in profile  # UTF-8, not é
    with pytest.raises(ValueError, match="control character"):
        development_routes.confined_profile(Path(str(tmp_path) + "\n"))
    with pytest.raises(FileNotFoundError):
        development_routes.confined_profile(tmp_path / "missing")


@_MACOS_SANDBOX
def test_a_stand_in_child_writes_inside_its_job_and_is_refused_outside(tmp_path):
    from modellab.embeddings import development_routes

    job = tmp_path / "café job"
    (job / "cache").mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    shared = Path("/private/tmp") / f"modellab-lab539-{os.getpid()}-{tmp_path.name}.txt"
    profile = ["/usr/bin/sandbox-exec", "-p", development_routes.confined_profile(job)]
    try:
        ran = _stand_in(profile, job / "inside.txt", job / "cache" / "deep.txt", "/dev/null", outside, shared)
        assert ran.returncode == 0, ran.stderr
        assert ran.stdout.split() == ["written", "written", "written", "refused", "refused", "offline"]
        assert (job / "inside.txt").read_text() == "x" and not outside.exists() and not shared.exists()
        # The same child under offline.sb, as evaluate.py run by hand starts its tools: offline,
        # but writes anywhere.
        today = _stand_in(["/usr/bin/sandbox-exec", "-f", str(development_routes._PROFILE)], outside)
        assert today.stdout.split() == ["written", "offline"]
    finally:
        shared.unlink(missing_ok=True)


@_MACOS_SANDBOX
def test_the_job_may_be_named_through_the_var_link(tmp_path):
    """macOS matches the real path (/private/var/...), so the profile resolves the job first."""
    from modellab.embeddings import development_routes

    real = tmp_path.resolve()
    if not str(real).startswith("/private/var/"):
        pytest.skip(f"the temporary folder {real} is not under /private/var")
    job = Path(str(real).removeprefix("/private")) / "job"
    job.mkdir()
    ran = _stand_in(["/usr/bin/sandbox-exec", "-p", development_routes.confined_profile(job)], job / "inside.txt")
    assert ran.stdout.split() == ["written", "offline"], ran.stderr


@_MACOS_SANDBOX
def test_evaluate_inside_the_confined_profile_sees_it_is_offline_and_its_tools_write_only_in_the_job(tmp_path):
    """evaluate.py under the confined profile, with the session's environment
    (`optional._environment`: TMPDIR and caches in the job, no HOME): it sees the network
    is denied, starts its tool directly (no nesting), and the tool's output file, which
    evaluate.py creates in its output folder, is written inside the job and refused
    outside it. The tool here is a stand-in, not the real MiniLM, node or Outpost."""
    import subprocess

    from modellab.embeddings import development_routes, optional

    job = tmp_path / "job"
    job.mkdir()
    tool = tmp_path / "tool.py"
    tool.write_text("print('measured')\n")
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import importlib.util, sys\n"
        "from pathlib import Path\n"
        "spec = importlib.util.spec_from_file_location('development_evaluate', sys.argv[1])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "try:\n"
        "    print(module._network_denied(), module._outside(['/usr/bin/python3', '-I', sys.argv[3]], Path(sys.argv[2]), timeout=30).read_text().strip())\n"
        "except PermissionError:\n"
        "    print(module._network_denied(), 'refused')\n")
    profile = ["/usr/bin/sandbox-exec", "-p", development_routes.confined_profile(job)]
    environment = {**optional._environment(job), "PYTHONPATH": str(Path(development_routes.__file__).parents[2])}
    for target, expected in ((job / "vectors.json", ["True", "measured"]), (tmp_path / "vectors.json", ["True", "refused"])):
        ran = subprocess.run([*profile, sys.executable, "-I", "-B", str(probe), str(development_routes._EXAMPLE), str(target), str(tool)],
                             capture_output=True, text=True, timeout=120, env=environment)
        assert ran.returncode == 0, ran.stderr
        assert ran.stdout.split() == expected
    assert not (tmp_path / "vectors.json.running").exists()
    leftovers = sorted(path.relative_to(job).as_posix() for path in job.rglob("*"))
    assert leftovers == ["vectors.json.running"]  # nothing else written, even in the job


_REAL_RERUN = pytest.mark.skipif(
    sys.platform != "darwin" or not os.environ.get("MODELLAB_DEVELOPMENT_EVAL_CONFIG")
    or os.environ.get("MODELLAB_TEST_REAL_CONFINED_RERUN") != "1",
    reason="real confined rerun; needs macOS, MODELLAB_DEVELOPMENT_EVAL_CONFIG naming the MiniLM environment, "
           "model assets, an Outpost checkout and a prepared comparison, and MODELLAB_TEST_REAL_CONFINED_RERUN=1",
)


@_REAL_RERUN
def test_the_real_rerun_completes_with_writes_confined_to_its_job(lab):
    """The check `_CONFINE_WRITES` was switched on after: the real tools, offline, writing
    only in the job, with the sandbox the route starts as shipped. Run it on the machine with
    the prerequisites; if it fails, the sandbox's refusals in the system log
    (/usr/bin/log show --predicate 'sender == \"Sandbox\"') name what was written."""
    from modellab.embeddings import development_routes

    assert development_routes._local_config() is not None, "MODELLAB_DEVELOPMENT_EVAL_CONFIG is set but not usable"
    assert development_routes._CONFINE_WRITES is True
    reply = lab.client.post("/api/embeddings/development/rerun", json={})
    assert reply.status_code == 200, reply.text
    assert reply.json()["configured"] is True and len(reply.json()["revision"]) == 64
