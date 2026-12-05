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
    revision = "78f542e22e6ebe75e32b7ec6a523d62c04ab5bbca1b84ee113d72d7c25a2c02e"
    assert overview["revision"] == revision and overview["recorded_on"] == "2026-12-02"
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
    # evaluate.py and every tool it starts run inside one offline sandbox.
    assert seen and seen[0][:5] == ["/usr/bin/sandbox-exec", "-f", str(development_routes._PROFILE),
                                    "/usr/bin/python3", str(development_routes._EXAMPLE)]
