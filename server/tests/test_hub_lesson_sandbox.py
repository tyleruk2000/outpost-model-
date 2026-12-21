"""The Hub lesson's sandbox. The profile's rules are checked on any computer; a real child
under the real profile is checked only where macOS's `sandbox-exec` and the Hub lesson's
optional environment are (`needs_macos_sandbox_and_hub_runtime`), and the real model only
with `MODELLAB_TEST_CLIPSEG_DIR` (`needs_clipseg_files`)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from hub_lesson_support import FakeWorker, ended, header, make_runs, png
from modellab.hub_lesson import process
from modellab.hub_lesson.process import Launch, Limits, run_profile
from modellab.hub_lesson.runs import parse_request
from modellab.tuning.chat_process import profile_string, runtime_environment
from prerequisites import (CLIPSEG_DIR_VARIABLE, HUB_MODELS_RUNTIME, SANDBOX_EXEC, needs_clipseg_files,
                           needs_macos_sandbox_and_hub_runtime)


def job_folder(tmp_path: Path) -> Path:
    job = Path(os.path.realpath(tmp_path)) / "data" / "hub-lesson" / "jobs" / ("a" * 32)
    for name in ("output", "cache", "input"):
        (job / name).mkdir(parents=True)
    return job


def test_the_profile_denies_the_network_and_names_only_its_roots(tmp_path):
    job = job_folder(tmp_path)
    model = Path(os.path.realpath(tmp_path)) / "model"
    model.mkdir()
    profile = run_profile(job, model, Path(sys.executable))
    assert "(deny network*)" in profile
    assert "(deny file-write*)" in profile
    assert f"(allow file-write* (subpath {profile_string(job / 'output')}) " \
           f"(subpath {profile_string(job / 'cache')}) (literal \"/dev/null\"))" in profile
    reads = profile.split("(allow file-read-data ", 1)[1].split("\n", 1)[0]
    for root in (job, model, process.HUB_MODELS):
        assert f"(subpath {profile_string(root)})" in reads
    assert f"(subpath {profile_string(job.parent)})" not in reads  # not the other jobs, nor the data folder
    assert "(deny process-exec)" in profile and "(allow signal (target self))" in profile
    # Wherever the data folder is (not only under /Users), only the job and the model in it are
    # readable: the profile's last read rules deny the data folder, then allow those again.
    data = job.parents[2]
    last = profile.rstrip("\n").split("\n")[-2:]
    assert last[0] == f"(deny file-read-data (subpath {profile_string(data)}))"
    assert last[1].startswith("(allow file-read-data ") and f"(subpath {profile_string(job)})" in last[1]
    assert f"(subpath {profile_string(model)})" in last[1] and f"(literal {profile_string(job.parent)})" not in last[1]


def test_the_child_environment_is_an_allow_list(tmp_path):
    environment = runtime_environment(tmp_path)
    assert environment["HF_HUB_OFFLINE"] == "1" and environment["TRANSFORMERS_OFFLINE"] == "1"
    assert Path(environment["HF_HOME"]).is_relative_to(tmp_path)
    assert not {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} & set(environment)


PROBE = textwrap.dedent('''
    import json, os, socket, sys
    job, beside, model_file, port = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    def attempt(call):
        try:
            call()
        except OSError as error:
            return error.errno
        return 0
    def connect():
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            pass
    def resolve():
        socket.getaddrinfo("huggingface.co", 443)
    def write(path):
        return lambda: open(path, "xb").close()
    def read(path):
        return lambda: open(path, "rb").read()
    print(json.dumps(dict(
        connect_loopback=attempt(connect), resolve_hub=attempt(resolve),
        write_job=attempt(write(os.path.join(job, "denied"))),
        write_input=attempt(write(os.path.join(job, "input", "denied"))),
        write_beside=attempt(write(os.path.join(os.path.dirname(beside), "denied"))),
        write_output=attempt(write(os.path.join(job, "output", "allowed"))),
        write_cache=attempt(write(os.path.join(job, "cache", "allowed"))),
        read_beside=attempt(read(beside)),
        list_jobs=attempt(lambda: os.listdir(os.path.dirname(job))),
        list_models=attempt(lambda: os.listdir(os.path.dirname(os.path.dirname(model_file)))),
        read_picture=attempt(read(os.path.join(job, "input", "picture"))),
        read_model=attempt(read(model_file)))))
''')


@pytest.fixture(scope="module")
def boundary(tmp_path_factory):
    """One real child of the hub environment under the lesson's real profile."""
    if sys.platform != "darwin" or not SANDBOX_EXEC.is_file() or not HUB_MODELS_RUNTIME.is_file():
        pytest.skip("needs macOS sandbox-exec and the Hub lesson's optional environment")
    tmp_path = tmp_path_factory.mktemp("boundary")
    job = job_folder(tmp_path)
    (job / "input" / "picture").write_bytes(png())
    beside = job.parents[2] / "secret.txt"  # in the data folder, beside the job
    beside.write_text("not for the child")
    model = job.parents[2] / "hub-models" / "clipseg"  # where the lab keeps it, in the data folder
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    try:
        profile = run_profile(job, model, HUB_MODELS_RUNTIME)
        child = subprocess.run([str(SANDBOX_EXEC), "-p", profile, str(HUB_MODELS_RUNTIME), "-I", "-B", "-c", PROBE,
                                str(job), str(beside), str(model / "config.json"), str(listener.getsockname()[1])],
                               capture_output=True, timeout=60, env=runtime_environment(job))
    finally:
        listener.close()
    assert child.returncode == 0, child.stderr
    return json.loads(child.stdout)


@needs_macos_sandbox_and_hub_runtime
def test_real_child_under_the_profile_cannot_reach_the_network(boundary):
    assert boundary["connect_loopback"] != 0
    assert boundary["resolve_hub"] != 0 if isinstance(boundary["resolve_hub"], int) else True


@needs_macos_sandbox_and_hub_runtime
def test_real_child_cannot_write_outside_output(boundary):
    assert boundary["write_job"] == boundary["write_input"] == boundary["write_beside"] == 1  # EPERM
    assert boundary["write_output"] == boundary["write_cache"] == 0


@needs_macos_sandbox_and_hub_runtime
def test_real_child_cannot_read_outside_its_roots(boundary):
    assert boundary["read_beside"] == 1  # EPERM: the data folder beside the job
    assert boundary["list_jobs"] == boundary["list_models"] == 1  # nor the names of other runs or models
    assert boundary["read_picture"] == boundary["read_model"] == 0


def _tiny_clipseg(folder: Path) -> Path:
    """A random-weight CLIPSeg written by the examples suite's own builder (no download)."""
    tests = process.HUB_MODELS / "tests"
    code = f"import sys; sys.path.insert(0, {str(tests)!r}); from pathlib import Path; " \
           f"from tiny_clipseg import build; build(Path({str(folder)!r}))"
    subprocess.run([str(HUB_MODELS_RUNTIME), "-c", code], check=True, capture_output=True, timeout=300,
                   cwd=process.HUB_MODELS)
    return folder


def _real_runs(tmp_path: Path, model: Path, **options):
    data = Path(os.path.realpath(tmp_path)) / "data"
    data.mkdir()
    launch = Launch(python=HUB_MODELS_RUNTIME)  # child.py under sandbox-exec, as the lab runs it
    return data, make_runs(data, FakeWorker(), tmp=Path(os.path.realpath(tmp_path)), stand_in=launch,
                           verify_model=lambda data, check_stop: model, **options)


@needs_macos_sandbox_and_hub_runtime
def test_real_child_runs_a_tiny_clipseg_under_the_sandbox(tmp_path):
    model = _tiny_clipseg(Path(os.path.realpath(tmp_path)) / "tiny")
    data, runs = _real_runs(tmp_path, model, limits=Limits(deadline_seconds=120))
    runs.start(parse_request(header(["a cat", "a remote"])), png(64, 48), "image/png")
    final = ended(runs, 150)
    assert final["state"] == "finished", final
    result = runs.latest()
    assert result["reply"]["image_width"] == 64 and result["reply"]["grid"] == 352
    assert [s["name"] for s in final["stages"]][:2] == ["check_model_files", "start_process"]
    assert result["peak_rss_bytes"] > 0


@needs_macos_sandbox_and_hub_runtime
def test_real_child_stopped_while_loading_leaves_nothing(tmp_path):
    model = _tiny_clipseg(Path(os.path.realpath(tmp_path)) / "tiny")
    started = []
    real = process.subprocess.Popen

    def recording(*args, **kwargs):
        child = real(*args, **kwargs)
        started.append(child)
        return child

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(process.subprocess, "Popen", recording)
        data, runs = _real_runs(tmp_path, model)
        summary = runs.start(parse_request(header(["a cat"])), png(), "image/png")
        while not started:
            pass
        assert runs.stop(summary["id"])["state"] == "stopped"
    from hub_lesson_support import gone

    assert gone(started[0].pid)


@needs_macos_sandbox_and_hub_runtime
@needs_clipseg_files
def test_real_clipseg_runs_under_the_sandbox(tmp_path):
    model = Path(os.environ[CLIPSEG_DIR_VARIABLE])
    data, runs = _real_runs(tmp_path, model)
    runs.start(parse_request(header(["a cat", "a remote", "a blanket"])), png(640, 480), "image/png")
    final = ended(runs, 200)
    assert final["state"] == "finished", final
    assert runs.latest()["reply"]["classes"]["tokenizer"]
