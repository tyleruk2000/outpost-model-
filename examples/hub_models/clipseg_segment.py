"""Run CLIPSeg on a picture and some phrases, as the Hub lesson does, without the lab.

    uv run --locked --offline python clipseg_segment.py --model DIR --image FILE \\
        --phrase "a cat" --phrase "a remote" --phrase "a blanket" --threshold 0.5

`segment` is the transformers example from `CLIPSegForImageSegmentation.forward`'s
docstring (transformers v4.57.6, `modeling_clipseg.py` lines 1251 to 1269, kept in
`pinned/`) with three changes, and nothing else:

1. the picture comes from a local file (`open_picture`), not `load_image(url)`;
2. `from_pretrained` reads a local folder with `local_files_only=True` (and, for the model,
   `use_safetensors=True`) instead of the Hub name, so nothing is fetched;
3. the logits are turned into scores between 0 and 1 with a sigmoid; `statistics` then
   counts the squares whose score is at least a threshold. The library's example stops at
   the logits.

The lab's model process (`child.py`) calls this same function, so the lab's table and the
one printed here cannot drift apart. Runs on the CPU.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor, CLIPSegForImageSegmentation

GRID = 352  # the processor resizes to 352 x 352; the model gives one 352 x 352 grid a phrase
MAX_SIDE = 4096
MAX_PIXELS = 16_777_216
MAX_TOKENS = 77  # text_config.max_position_embeddings and the tokeniser's model_max_length
MAX_PHRASES = 4
MAX_PHRASE_CHARACTERS = 60

ErrorCode = Literal["picture_unreadable", "picture_too_large", "phrase_too_long", "model_files"]

# One fixed sentence a code: never the phrase, a path or Pillow's own message.
DETAILS: dict[str, str] = {
    "picture_unreadable": "The picture could not be read as a PNG or JPEG.",
    "picture_too_large": "The picture is over 4,096 pixels a side or 16,777,216 pixels in all.",
    "phrase_too_long": "A phrase is longer than the model's 77 tokens.",
    "model_files": "The model folder could not be loaded.",
}


class SegmentError(Exception):
    """A refusal with a code the lab shows: the picture, a phrase or the model files."""

    def __init__(self, code: ErrorCode) -> None:
        self.code = code
        super().__init__(DETAILS[code])


StageName = Literal["load_processor", "load_model", "prepare", "call", "post"]


@dataclass(frozen=True)
class Stage:
    name: StageName
    seconds: float
    shapes: dict[str, list[int]] = field(default_factory=dict)
    dtypes: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Segmentation:
    image_width: int  # after the EXIF turn: the picture as it is shown
    image_height: int
    grid: int
    probabilities: np.ndarray  # float32, (phrases, 352, 352)
    logits_min: list[float]
    logits_max: list[float]
    token_counts: list[int]  # with the start and end tokens
    versions: dict[str, str]
    classes: dict[str, str]  # the tokeniser and image processor transformers built
    stages: list[Stage]


@dataclass(frozen=True)
class PhraseStats:
    highest: float
    highest_row: int  # the first square (row by row) with the highest score, 0 to 351
    highest_col: int
    highest_x: int  # that square's centre in the picture's pixels
    highest_y: int
    mean: float
    cells_at_or_above: int
    share: float  # of the 123,904 squares
    box: tuple[int, int, int, int] | None  # (x0, y0, x1, y1) of the outermost squares' centres


def open_picture(path: Path) -> Image.Image:
    """Open a PNG or JPEG, refusing a large one from its header before any pixel is decoded.

    Pillow's own limit (`Image.MAX_IMAGE_PIXELS`) is not enough: between one and two times
    that limit it only warns, so the warning is made an error here as well. The picture is
    turned by its EXIF orientation once, so the width and height are as it is shown.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(path, formats=["PNG", "JPEG"])
            width, height = image.size
            if width > MAX_SIDE or height > MAX_SIDE or width * height > MAX_PIXELS:
                image.close()
                raise SegmentError("picture_too_large")
            image.load()
            turned = ImageOps.exif_transpose(image)
            return turned.convert("RGB")
    except SegmentError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise SegmentError("picture_too_large") from None
    except Exception:  # Pillow raises many kinds for a file it cannot decode
        raise SegmentError("picture_unreadable") from None


def check_phrases(phrases: list[str]) -> None:
    if not 1 <= len(phrases) <= MAX_PHRASES:
        raise ValueError(f"Give 1 to {MAX_PHRASES} phrases.")
    if any(not isinstance(p, str) or not 1 <= len(p) <= MAX_PHRASE_CHARACTERS for p in phrases):
        raise ValueError(f"Each phrase is 1 to {MAX_PHRASE_CHARACTERS} characters.")


def library_versions() -> dict[str, str]:
    packages = ("torch", "transformers", "tokenizers", "safetensors", "numpy", "pillow")
    return {"python": platform.python_version(), **{name: version(name) for name in packages}}


def _shapes(tensors: dict[str, torch.Tensor]) -> tuple[dict[str, list[int]], dict[str, str]]:
    shapes = {name: list(t.shape) for name, t in tensors.items()}
    dtypes = {name: str(t.dtype).removeprefix("torch.") for name, t in tensors.items()}
    return shapes, dtypes


def segment(model_dir: Path, image_path: Path, phrases: list[str], *,
            on_stage: Callable[[Stage], None] = lambda stage: None) -> Segmentation:
    """One score grid for each phrase: where in the picture CLIPSeg puts that phrase."""
    check_phrases(phrases)
    image = open_picture(image_path)
    stages: list[Stage] = []

    def finish(name: StageName, started: float, tensors: dict[str, torch.Tensor] | None = None):
        shapes, dtypes = _shapes(tensors or {})
        stage = Stage(name, time.perf_counter() - started, shapes, dtypes)
        stages.append(stage)
        on_stage(stage)

    started = time.perf_counter()
    try:
        processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    except (OSError, ValueError, KeyError):
        raise SegmentError("model_files") from None
    finish("load_processor", started)

    # Counted, never cut: the example pads and does not truncate, so a longer phrase would
    # be an error inside the model. Refused here, before the weights load.
    limit = min(MAX_TOKENS, processor.tokenizer.model_max_length)
    token_counts = [len(processor.tokenizer(p)["input_ids"]) for p in phrases]
    if any(count > limit for count in token_counts):
        raise SegmentError("phrase_too_long")

    started = time.perf_counter()
    try:
        model = CLIPSegForImageSegmentation.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True)
    except (OSError, ValueError, KeyError):
        raise SegmentError("model_files") from None
    model = model.to("cpu").eval()
    finish("load_model", started)

    started = time.perf_counter()
    inputs = processor(text=phrases, images=[image] * len(phrases), padding=True,
                       return_tensors="pt")
    finish("prepare", started, dict(inputs))

    started = time.perf_counter()
    with torch.inference_mode():
        outputs = model(**inputs)
    logits = outputs.logits
    finish("call", started, {"logits": logits})

    started = time.perf_counter()
    scores = torch.sigmoid(logits)
    probabilities = scores.numpy().astype(np.float32, copy=False)
    finish("post", started, {"probabilities": scores})

    if probabilities.shape != (len(phrases), GRID, GRID):
        raise RuntimeError(f"Expected {len(phrases)} grids of {GRID} x {GRID}, "
                           f"got {tuple(probabilities.shape)}")
    planes = logits.numpy()
    return Segmentation(
        image_width=image.width, image_height=image.height, grid=GRID,
        probabilities=probabilities,
        logits_min=[float(plane.min()) for plane in planes],
        logits_max=[float(plane.max()) for plane in planes],
        token_counts=token_counts, versions=library_versions(),
        classes={"tokenizer": type(processor.tokenizer).__name__,
                 "image_processor": type(processor.image_processor).__name__},
        stages=stages)


def statistics(probabilities: np.ndarray, threshold: float, image_width: int,
               image_height: int) -> list[PhraseStats]:
    """Per phrase: the highest score and where, the mean, and the squares at or above.

    A square's position in the picture is its centre scaled by width / 352 and
    height / 352, rounded down. The scores are float32; they are compared with the
    threshold as doubles, as the page compares them.
    """
    grid = probabilities.shape[-1]
    rows = []
    for plane in probabilities:
        flat = int(np.argmax(plane))
        row, col = divmod(flat, grid)
        wide = plane.astype(np.float64)
        mask = wide >= threshold
        count = int(mask.sum())
        box = None
        if count:
            rows_in, cols_in = np.nonzero(mask)
            box = (_x(int(cols_in.min()), image_width, grid), _x(int(rows_in.min()), image_height, grid),
                   _x(int(cols_in.max()), image_width, grid), _x(int(rows_in.max()), image_height, grid))
        rows.append(PhraseStats(
            highest=float(plane[row, col]), highest_row=row, highest_col=col,
            highest_x=_x(col, image_width, grid), highest_y=_x(row, image_height, grid),
            mean=float(wide.mean()), cells_at_or_above=count, share=count / (grid * grid),
            box=box))
    return rows


def _x(cell: int, pixels: int, grid: int) -> int:
    return math.floor((cell + 0.5) * pixels / grid)


def table(phrases: list[str], rows: list[PhraseStats], logits_min: list[float],
          logits_max: list[float], *, threshold: float, image_width: int,
          image_height: int) -> str:
    """The text the script prints and the lab's numbers match: one line a phrase."""
    lines = [f"Picture {image_width} x {image_height} pixels; grid {GRID} x {GRID}; "
             f"threshold {threshold:.2f}",
             "phrase | highest score | square (row, column) | pixel (x, y) | mean score | "
             "squares at or above | share | box (x0, y0, x1, y1) | lowest logit | highest logit"]
    for phrase, row, low, high in zip(phrases, rows, logits_min, logits_max, strict=True):
        box = "none" if row.box is None else "({}, {}, {}, {})".format(*row.box)
        lines.append(" | ".join([
            phrase, f"{row.highest:.4f}", f"({row.highest_row}, {row.highest_col})",
            f"({row.highest_x}, {row.highest_y})", f"{row.mean:.4f}",
            f"{row.cells_at_or_above}", f"{row.share:.2%}", box, f"{low:.3f}", f"{high:.3f}"]))
    return "\n".join(lines) + "\n"


def quiet_libraries() -> None:
    """Keep transformers' advice off the terminal; refusals and the table are what is shown."""
    from transformers.utils import logging

    logging.set_verbosity_error()
    warnings.filterwarnings("ignore", message="The following named arguments are not valid")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CLIPSeg on a picture and some phrases.")
    parser.add_argument("--model", type=Path, required=True,
                        help="the folder holding the downloaded CLIPSeg files")
    parser.add_argument("--image", type=Path, required=True, help="a PNG or JPEG picture")
    parser.add_argument("--phrase", action="append", required=True,
                        help="what to look for; give 1 to 4")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="squares scoring at least this count as in the mask (default 0.5)")
    arguments = parser.parse_args(argv)
    if not 0.0 <= arguments.threshold <= 1.0:
        parser.error("the threshold is between 0 and 1")
    quiet_libraries()
    try:
        result = segment(arguments.model, arguments.image, arguments.phrase)
    except ValueError as error:
        parser.error(str(error))
    except SegmentError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    rows = statistics(result.probabilities, arguments.threshold, result.image_width,
                      result.image_height)
    sys.stdout.write(table(arguments.phrase, rows, result.logits_min, result.logits_max,
                           threshold=arguments.threshold, image_width=result.image_width,
                           image_height=result.image_height))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
