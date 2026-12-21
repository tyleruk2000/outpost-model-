"""`segment`, `open_picture` and `statistics` on a random-weight CLIPSeg (no download)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageFile

import clipseg_segment
from clipseg_segment import (GRID, PhraseStats, SegmentError, open_picture, segment,
                             statistics, table)
from tiny_clipseg import picture, tiny_model  # noqa: F401  (a fixture)

EXAMPLE_PHRASES = ["a cat", "a remote", "a blanket"]


def test_shapes_follow_the_docstring(tiny_model, tmp_path):
    seen = []
    result = segment(tiny_model, picture(tmp_path / "p.png"), EXAMPLE_PHRASES,
                     on_stage=seen.append)
    assert result.probabilities.shape == (3, 352, 352)
    assert result.probabilities.dtype == np.float32
    assert result.grid == GRID == 352
    assert (result.image_width, result.image_height) == (64, 48)
    names = [stage.name for stage in result.stages]
    assert names == ["load_processor", "load_model", "prepare", "call", "post"]
    assert [stage.name for stage in seen] == names
    prepare = result.stages[2]
    assert prepare.shapes["pixel_values"] == [3, 3, 352, 352]
    assert prepare.dtypes["pixel_values"] == "float32"
    assert prepare.shapes["input_ids"][0] == 3
    assert result.stages[3].shapes["logits"] == [3, 352, 352]
    assert all(stage.seconds >= 0 for stage in result.stages)
    assert result.classes == {"tokenizer": "CLIPTokenizerFast",
                              "image_processor": "ViTImageProcessor"}
    assert set(result.versions) >= {"python", "torch", "transformers", "tokenizers",
                                    "safetensors", "numpy", "pillow"}
    assert result.versions["transformers"] == "4.57.6"


def test_one_phrase_keeps_its_axis(tiny_model, tmp_path):
    result = segment(tiny_model, picture(tmp_path / "p.png"), ["a cat"])
    assert result.probabilities.shape == (1, 352, 352)


def test_probabilities_are_the_sigmoid_of_the_logits(tiny_model, tmp_path, monkeypatch):
    captured = {}
    original = torch.sigmoid

    def spy(tensor):
        captured["logits"] = tensor.detach().clone()
        return original(tensor)

    monkeypatch.setattr(clipseg_segment.torch, "sigmoid", spy)
    result = segment(tiny_model, picture(tmp_path / "p.png"), EXAMPLE_PHRASES)
    logits = captured["logits"].numpy()
    expected = (1.0 / (1.0 + np.exp(-logits.astype(np.float64)))).astype(np.float32)
    np.testing.assert_allclose(result.probabilities, expected, rtol=1e-6, atol=1e-7)
    assert result.logits_min == [float(plane.min()) for plane in logits]
    assert result.logits_max == [float(plane.max()) for plane in logits]
    assert (result.probabilities > 0).all() and (result.probabilities < 1).all()


def _planes(*values: float) -> np.ndarray:
    return np.stack([np.full((GRID, GRID), v, dtype=np.float32) for v in values])


def test_statistics_threshold_edges():
    below, above, equal = statistics(_planes(0.2, 0.8, 0.5), 0.5, 352, 352)
    assert below.cells_at_or_above == 0 and below.share == 0.0 and below.box is None
    assert above.cells_at_or_above == GRID * GRID and above.share == 1.0
    assert above.box == (0, 0, 351, 351)
    assert equal.cells_at_or_above == GRID * GRID  # exactly the threshold counts as at or above
    assert below.highest == pytest.approx(0.2) and below.mean == pytest.approx(0.2)
    assert (below.highest_row, below.highest_col) == (0, 0)  # the first of equal values


def test_threshold_is_compared_as_a_double():
    # 0.3 as a float32 is 0.30000001192...; the page compares the stored float32 with the
    # double 0.3, so the same comparison here keeps the counts the same on both sides.
    plane = _planes(float(np.float32(0.3)))
    assert statistics(plane, 0.3, 352, 352)[0].cells_at_or_above == GRID * GRID
    plane = _planes(0.29999998)
    assert statistics(plane, 0.3, 352, 352)[0].cells_at_or_above == 0


def test_box_in_picture_pixels():
    plane = np.zeros((1, GRID, GRID), dtype=np.float32)
    plane[0, 10, 20] = 0.9
    plane[0, 30, 40] = 0.7
    (square,) = statistics(plane, 0.5, 704, 352)
    assert (square.highest_row, square.highest_col) == (10, 20)
    # A cell's centre, scaled by width / 352 and height / 352, rounded down: x doubles.
    assert (square.highest_x, square.highest_y) == (41, 10)
    assert square.box == (41, 10, 81, 30)
    assert square.cells_at_or_above == 2
    assert square.share == pytest.approx(2 / (GRID * GRID))
    assert square.highest == pytest.approx(0.9)


def test_exif_rotation_is_applied_once(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 degrees clockwise to display
    path = picture(tmp_path / "portrait.jpg", (40, 20), format="JPEG", exif=exif.tobytes())
    image = open_picture(path)
    assert image.size == (20, 40)
    assert image.mode == "RGB"
    assert 0x0112 not in image.getexif()  # turned once; turning again would change nothing


def test_side_over_4096_refused(tmp_path):
    path = picture(tmp_path / "wide.png", (4097, 1))
    with pytest.raises(SegmentError) as refused:
        open_picture(path)
    assert refused.value.code == "picture_too_large"


def test_pixels_between_one_and_two_limits_refused(tmp_path, monkeypatch):
    # 25,000,000 pixels: no side over 4,096 would hide it, and Pillow alone would decode it
    # (its own limit is higher, and between one and two times that limit it only warns).
    path = tmp_path / "big.png"
    Image.new("L", (5000, 5000)).save(path)
    loads = []
    monkeypatch.setattr(ImageFile.ImageFile, "load",
                        lambda self: loads.append(self) or (_ for _ in ()).throw(AssertionError))
    with pytest.raises(SegmentError) as refused:
        open_picture(path)
    assert refused.value.code == "picture_too_large"
    assert loads == []


def test_pillow_warning_band_is_an_error(tmp_path, monkeypatch):
    # With Pillow's limit lowered below this picture, its warning band must refuse too.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 64 * 48 - 1)
    with pytest.raises(SegmentError) as refused:
        open_picture(picture(tmp_path / "p.png"))
    assert refused.value.code == "picture_too_large"


@pytest.mark.parametrize("format", ["GIF", "WEBP"])
def test_gif_and_webp_refused(tmp_path, format):
    path = picture(tmp_path / f"p.{format.lower()}", format=format)
    with pytest.raises(SegmentError) as refused:
        open_picture(path)
    assert refused.value.code == "picture_unreadable"


def test_truncated_png_refused(tmp_path):
    path = picture(tmp_path / "p.png", (200, 200))
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(SegmentError) as refused:
        open_picture(path)
    assert refused.value.code == "picture_unreadable"


def test_not_a_picture_refused(tmp_path):
    path = tmp_path / "p.png"
    path.write_bytes(b"not a picture at all")
    with pytest.raises(SegmentError) as refused:
        open_picture(path)
    assert refused.value.code == "picture_unreadable"


def test_phrase_past_77_tokens_refused(tiny_model, tmp_path):
    long = "🐱" * 30  # 30 characters, 122 tokens: refused by tokens, never cut to 77
    with pytest.raises(SegmentError) as refused:
        segment(tiny_model, picture(tmp_path / "p.png"), ["a cat", long])
    assert refused.value.code == "phrase_too_long"


def test_phrase_of_exactly_77_tokens_accepted_and_78_refused(tiny_model, tmp_path):
    # Within 60 characters: 18 emoji of four byte-level tokens each, three letters of one
    # token each, and the start and end tokens make exactly 77; one more emoji makes 81.
    image = picture(tmp_path / "p.png")
    accepted = "🐱" * 18 + "x" * 3
    result = segment(tiny_model, image, [accepted])
    assert result.token_counts == [segment_token_count(tiny_model, accepted)] == [77]
    refused_phrase = "🐱" * 19 + "x" * 3
    assert segment_token_count(tiny_model, refused_phrase) > 77
    with pytest.raises(SegmentError) as refused:
        segment(tiny_model, image, [refused_phrase])
    assert refused.value.code == "phrase_too_long"


def segment_token_count(model_dir: Path, phrase: str) -> int:
    from transformers import AutoTokenizer
    tokeniser = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    return len(tokeniser(phrase)["input_ids"])


def test_unicode_phrase_accepted(tiny_model, tmp_path):
    phrases = ["un café", "a cat 🐱"]
    result = segment(tiny_model, picture(tmp_path / "p.png"), phrases)
    assert result.probabilities.shape == (2, 352, 352)
    # Counted in tokens, not characters: the emoji alone is four byte-level tokens here.
    assert result.token_counts == [segment_token_count(tiny_model, p) for p in phrases]
    assert result.token_counts[1] > len("a cat 🐱".split()) + 2


@pytest.mark.parametrize("phrases", [[], ["a"] * 5, [""], ["x" * 61]])
def test_phrase_rules(tiny_model, tmp_path, phrases):
    with pytest.raises(ValueError):
        segment(tiny_model, picture(tmp_path / "p.png"), phrases)


def test_missing_model_files_refused(tmp_path):
    with pytest.raises(SegmentError) as refused:
        segment(tmp_path / "nothing", picture(tmp_path / "p.png"), ["a cat"])
    assert refused.value.code == "model_files"


def test_offline_load(tiny_model, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    calls = []
    for cls in (clipseg_segment.AutoProcessor, clipseg_segment.CLIPSegForImageSegmentation):
        original = cls.from_pretrained.__func__

        def wrapped(klass, *args, _original=original, **kwargs):
            calls.append((klass.__name__, args, kwargs))
            return _original(klass, *args, **kwargs)

        monkeypatch.setattr(cls, "from_pretrained", classmethod(wrapped))
    segment(tiny_model, picture(tmp_path / "p.png"), ["a cat"])
    processor, model = calls
    assert processor[1] == (tiny_model,) and processor[2] == {"local_files_only": True}
    assert model[1] == (tiny_model,)
    assert model[2] == {"local_files_only": True, "use_safetensors": True}


def test_table_names_every_phrase_and_figure(tiny_model, tmp_path):
    result = segment(tiny_model, picture(tmp_path / "p.png"), EXAMPLE_PHRASES)
    rows = statistics(result.probabilities, 0.5, result.image_width, result.image_height)
    assert all(isinstance(row, PhraseStats) for row in rows)
    text = table(EXAMPLE_PHRASES, rows, result.logits_min, result.logits_max,
                 threshold=0.5, image_width=64, image_height=48)
    assert "64 x 48" in text and "threshold 0.50" in text
    for phrase in EXAMPLE_PHRASES:
        assert phrase in text
    assert len(text.strip().splitlines()) == 2 + len(EXAMPLE_PHRASES)


REAL_DIR = os.environ.get("MODELLAB_TEST_CLIPSEG_DIR")
REAL_PICTURE = os.environ.get("MODELLAB_TEST_CLIPSEG_PICTURE")


@pytest.mark.skipif(not (REAL_DIR and REAL_PICTURE),
                    reason="Set MODELLAB_TEST_CLIPSEG_DIR to the lab's downloaded CLIPSeg folder and "
                           "MODELLAB_TEST_CLIPSEG_PICTURE to the example picture to run the real model")
def test_real_model_on_the_example_picture():
    result = segment(Path(REAL_DIR), Path(REAL_PICTURE), EXAMPLE_PHRASES)
    assert result.probabilities.shape == (3, 352, 352)
    assert (result.image_width, result.image_height) == (640, 480)
    assert result.classes["image_processor"] == "ViTImageProcessor"
    assert all(count <= 77 for count in result.token_counts)
