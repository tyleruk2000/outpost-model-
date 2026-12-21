"""The Reproduce commands the page shows, run exactly as written."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from clipseg_segment import segment, statistics, table
from tiny_clipseg import picture, tiny_model  # noqa: F401  (a fixture)

HERE = Path(__file__).resolve().parents[1]
REPOSITORY = HERE.parents[1]
REPRODUCE = json.loads((HERE / "reproduce.json").read_text(encoding="utf-8"))


def test_reproduce_file_shape():
    assert set(REPRODUCE) == {"directory", "phrases", "threshold", "commands"}
    assert REPRODUCE["directory"] == "examples/hub_models"
    assert REPRODUCE["phrases"] == ["a cat", "a remote", "a blanket"]
    assert REPRODUCE["threshold"] == 0.5
    cd, sync, run = REPRODUCE["commands"]
    assert cd == "cd examples/hub_models"
    assert sync == "uv sync --locked --python 3.13"
    assert run.startswith("uv run --locked --offline python clipseg_segment.py ")
    assert '--model "{model}"' in run and '--image "{image}"' in run
    for phrase in REPRODUCE["phrases"]:
        assert f'--phrase "{phrase}"' in run
    assert run.endswith("--threshold 0.5")
    # Only the two placeholders are filled in; nothing else in the commands has braces.
    leftover = run.replace("{model}", "").replace("{image}", "")
    assert "{" not in leftover and "}" not in leftover


def fill(commands: list[str], model: Path, image: Path) -> list[str]:
    return [c.replace("{model}", str(model)).replace("{image}", str(image)) for c in commands]


def _run_as_written(model: Path, image: Path) -> str:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not on PATH, so the commands cannot run as the page shows them")
    script = " && ".join(fill(REPRODUCE["commands"], model, image))
    # From the repository's root, as a person who cloned it would; offline, so the test
    # never downloads (the environment is already synced to the lock when the suite runs).
    environment = {key: value for key, value in os.environ.items()
                   if key not in {"VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"}}
    environment.update({"UV_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                        "PATH": f"{Path(uv).parent}{os.pathsep}{environment.get('PATH', '')}"})
    completed = subprocess.run(["/bin/sh", "-c", script], cwd=REPOSITORY, capture_output=True,
                               env=environment, timeout=600)
    assert completed.returncode == 0, completed.stderr.decode()[-3000:]
    return completed.stdout.decode()


def _expected(model: Path, image: Path) -> str:
    phrases, threshold = REPRODUCE["phrases"], REPRODUCE["threshold"]
    result = segment(model, image, phrases)
    rows = statistics(result.probabilities, threshold, result.image_width, result.image_height)
    return table(phrases, rows, result.logits_min, result.logits_max, threshold=threshold,
                 image_width=result.image_width, image_height=result.image_height)


def test_reproduce_commands_run_as_written(tiny_model, tmp_path):
    image = picture(tmp_path / "my picture.png", (90, 60))
    printed = _run_as_written(tiny_model, image)
    assert printed == _expected(tiny_model, image)


REAL_DIR = os.environ.get("MODELLAB_TEST_CLIPSEG_DIR")
REAL_PICTURE = os.environ.get("MODELLAB_TEST_CLIPSEG_PICTURE")


@pytest.mark.skipif(not (REAL_DIR and REAL_PICTURE),
                    reason="Set MODELLAB_TEST_CLIPSEG_DIR to the lab's downloaded CLIPSeg folder and "
                           "MODELLAB_TEST_CLIPSEG_PICTURE to the example picture to run the real model")
def test_reproduce_commands_with_the_real_model():
    model, image = Path(REAL_DIR), Path(REAL_PICTURE)
    assert _run_as_written(model, image) == _expected(model, image)
