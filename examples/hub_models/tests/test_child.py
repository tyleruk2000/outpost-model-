"""The lab's model process (`child.py`) speaking its protocol, run as the lab runs it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from clipseg_segment import GRID, segment, statistics, table
from tiny_clipseg import picture, tiny_model  # noqa: F401  (a fixture)

HERE = Path(__file__).resolve().parents[1]
CHILD = HERE / "child.py"
PHRASES = ["a cat", "a remote", "a blanket"]


def _environment(root: Path, **extra: str) -> dict[str, str]:
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    return {"PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_HOME": str(cache / "hub"), "XDG_CACHE_HOME": str(cache), "TMPDIR": str(cache),
            "TOKENIZERS_PARALLELISM": "false", **extra}


def _job(tmp_path: Path) -> Path:
    job = tmp_path / "job"
    (job / "output").mkdir(parents=True)
    return job


def _request(model: Path, image: Path, job: Path, phrases=PHRASES, deadline=60) -> dict:
    return {"protocol": 1, "model_dir": str(model), "image": str(image), "phrases": phrases,
            "deadline_seconds": deadline, "output_dir": str(job / "output")}


def _run(request: dict, job: Path, **extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", "-B", str(CHILD)], cwd=job,
                          input=(json.dumps(request) + "\n").encode(), capture_output=True,
                          env=_environment(job, **extra), timeout=120)


def _reply(completed: subprocess.CompletedProcess) -> dict:
    lines = completed.stdout.decode().splitlines()
    assert len(lines) == 1, completed.stderr.decode()[-2000:]
    return json.loads(lines[0])


def _maps(job: Path, phrases: int) -> np.ndarray:
    data = (job / "output" / "maps.f32").read_bytes()
    assert len(data) == phrases * GRID * GRID * 4
    return np.frombuffer(data, dtype="<f4").reshape(phrases, GRID, GRID)


def test_child_reply_and_maps(tiny_model, tmp_path):
    job = _job(tmp_path)
    completed = _run(_request(tiny_model, picture(tmp_path / "p.png"), job), job)
    assert completed.returncode == 0
    reply = _reply(completed)
    assert set(reply) == {"protocol", "ok", "image_width", "image_height", "grid", "phrases",
                          "token_counts", "logits_min", "logits_max", "stages", "versions",
                          "classes"}
    assert reply["protocol"] == 1 and reply["ok"] is True
    assert (reply["image_width"], reply["image_height"], reply["grid"]) == (64, 48, 352)
    assert reply["phrases"] == 3 and len(reply["token_counts"]) == 3
    assert [s["name"] for s in reply["stages"]] == ["load_processor", "load_model", "prepare",
                                                    "call", "post"]
    assert reply["stages"][2]["shapes"]["pixel_values"] == [3, 3, 352, 352]
    assert reply["classes"] == {"tokenizer": "CLIPTokenizerFast",
                                "image_processor": "ViTImageProcessor"}
    maps = _maps(job, 3)
    assert ((maps > 0) & (maps < 1)).all()


def test_child_and_script_agree(tiny_model, tmp_path):
    image = picture(tmp_path / "p.png")
    job = _job(tmp_path)
    reply = _reply(_run(_request(tiny_model, image, job), job))
    maps = _maps(job, 3)
    from_child = table(PHRASES, statistics(maps, 0.5, reply["image_width"], reply["image_height"]),
                       reply["logits_min"], reply["logits_max"], threshold=0.5,
                       image_width=reply["image_width"], image_height=reply["image_height"])
    script = subprocess.run(
        [sys.executable, str(HERE / "clipseg_segment.py"), "--model", str(tiny_model),
         "--image", str(image), *[a for p in PHRASES for a in ("--phrase", p)],
         "--threshold", "0.5"], capture_output=True, env=_environment(tmp_path), timeout=120)
    assert script.returncode == 0, script.stderr.decode()[-2000:]
    assert script.stdout.decode() == from_child
    # And both equal the function called here, number for number.
    direct = segment(tiny_model, image, PHRASES)
    np.testing.assert_array_equal(direct.probabilities, maps)
    assert direct.logits_min == reply["logits_min"]
    assert direct.logits_max == reply["logits_max"]


@pytest.mark.parametrize(("make", "code"), [
    (lambda p: picture(p / "p.gif", format="GIF"), "picture_unreadable"),
    (lambda p: picture(p / "wide.png", (4097, 1)), "picture_too_large"),
])
def test_child_refuses_pictures_with_a_fixed_sentence(tiny_model, tmp_path, make, code):
    job = _job(tmp_path)
    image = make(tmp_path)
    completed = _run(_request(tiny_model, image, job), job)
    reply = _reply(completed)
    assert reply == {"protocol": 1, "ok": False, "code": code, "detail": reply["detail"]}
    assert str(tmp_path) not in reply["detail"] and image.name not in reply["detail"]
    assert not (job / "output" / "maps.f32").exists()


def test_child_refuses_a_long_phrase_without_repeating_it(tiny_model, tmp_path):
    job = _job(tmp_path)
    phrase = "🐱" * 30
    reply = _reply(_run(_request(tiny_model, picture(tmp_path / "p.png"), job,
                                 phrases=[phrase]), job))
    assert reply["ok"] is False and reply["code"] == "phrase_too_long"
    assert "🐱" not in reply["detail"]


def test_child_reports_missing_model_files(tmp_path):
    job = _job(tmp_path)
    reply = _reply(_run(_request(tmp_path / "absent", picture(tmp_path / "p.png"), job), job))
    assert reply["ok"] is False and reply["code"] == "model_files"


def test_reply_has_no_metadata(tiny_model, tmp_path):
    exif = Image.Exif()
    gps = exif.get_ifd(0x8825)
    gps[1] = "N"
    gps[2] = (51.0, 30.0, 26.0)
    exif[0x010F] = "SecretCameraMaker"
    jpeg = picture(tmp_path / "gps.jpg", format="JPEG", exif=exif.tobytes())
    text = PngImagePlugin.PngInfo()
    text.add_text("Comment", "PrivateNoteInAChunk")
    png = picture(tmp_path / "text.png", pnginfo=text)
    for image in (jpeg, png):
        job = tmp_path / f"job-{image.suffix[1:]}"
        (job / "output").mkdir(parents=True)
        completed = _run(_request(tiny_model, image, job), job)
        raw = completed.stdout.decode()
        reply = json.loads(raw)
        assert reply["ok"] is True
        for secret in ("SecretCameraMaker", "PrivateNoteInAChunk", "Comment", "GPS", "51.0",
                       "exif", "Exif", "info"):
            assert secret not in raw
        assert set(reply) == {"protocol", "ok", "image_width", "image_height", "grid",
                              "phrases", "token_counts", "logits_min", "logits_max", "stages",
                              "versions", "classes"}


@pytest.mark.parametrize("name", ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"])
def test_child_refuses_hf_token(tiny_model, tmp_path, name):
    job = _job(tmp_path)
    completed = _run(_request(tiny_model, picture(tmp_path / "p.png"), job), job,
                     **{name: "hf_not_a_real_token"})
    assert completed.returncode != 0
    assert completed.stdout == b""
    assert not (job / "output" / "maps.f32").exists()
    assert b"hf_not_a_real_token" not in completed.stderr


def test_child_refuses_an_unknown_request(tiny_model, tmp_path):
    job = _job(tmp_path)
    request = _request(tiny_model, picture(tmp_path / "p.png"), job)
    request["threshold"] = 0.5
    completed = _run(request, job)
    assert completed.returncode != 0 and completed.stdout == b""


@pytest.mark.parametrize("deadline", ["Infinity", "1e999", "0", "-1", "true"])
def test_child_refuses_a_deadline_that_is_not_a_finite_positive_number(tiny_model, tmp_path, deadline):
    # Python's JSON reader accepts Infinity and turns 1e999 into infinity; a child with an
    # endless deadline would never end itself, so the request is refused before any load.
    job = _job(tmp_path)
    request = json.dumps(_request(tiny_model, picture(tmp_path / "p.png"), job, deadline=1))
    request = request.replace('"deadline_seconds": 1', f'"deadline_seconds": {deadline}')
    completed = subprocess.run([sys.executable, "-I", "-B", str(CHILD)], cwd=job,
                               input=(request + "\n").encode(), capture_output=True,
                               env=_environment(job), timeout=120)
    assert completed.returncode != 0 and completed.stdout == b""
    assert not (job / "output" / "maps.f32").exists()


def _gone(pid: int, within: float) -> bool:
    end = time.monotonic() + within
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


def test_child_exits_when_its_parent_changes(tiny_model, tmp_path):
    # The picture is a FIFO nobody writes, so the child blocks opening it, as a long load
    # would; its parent then exits, leaving its stdin open (the test holds the write end).
    job = _job(tmp_path)
    fifo = tmp_path / "picture"
    os.mkfifo(fifo)
    read_end, write_end = os.pipe()
    starter = (
        "import os, subprocess, sys\n"
        f"child = subprocess.Popen([sys.executable, '-I', '-B', {str(CHILD)!r}],"
        f" stdin={read_end}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,"
        f" pass_fds=({read_end},), env={_environment(job)!r})\n"
        "print(child.pid, flush=True)\n"
        # Leave the child time to start its watch, so this tests a parent that changes.
        "import time; time.sleep(3)\n"
    )
    os.write(write_end, (json.dumps(_request(tiny_model, fifo, job, deadline=600)) + "\n").encode())
    parent = subprocess.run([sys.executable, "-c", starter], pass_fds=(read_end,),
                            capture_output=True, timeout=30)
    os.close(read_end)
    pid = int(parent.stdout.decode().strip())
    try:
        assert _gone(pid, within=8.0), "the child kept running after its parent went"
    finally:
        os.close(write_end)
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            pass


def test_child_exits_after_its_deadline(tiny_model, tmp_path):
    job = _job(tmp_path)
    fifo = tmp_path / "picture"
    os.mkfifo(fifo)
    child = subprocess.Popen([sys.executable, "-I", "-B", str(CHILD)], cwd=job,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, env=_environment(job))
    started = time.monotonic()
    child.stdin.write((json.dumps(_request(tiny_model, fifo, job, deadline=0.5)) + "\n").encode())
    child.stdin.flush()
    try:
        code = child.wait(timeout=30)
    finally:
        child.kill()
    # It ends itself 10 seconds after its deadline, as the lab's limit plus a grace.
    assert code == 3
    assert 10.0 <= time.monotonic() - started < 20.0
    assert child.stdout.read() == b""
