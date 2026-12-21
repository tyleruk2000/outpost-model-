# Optional CLIPSeg environment for the Hub model lesson

This folder holds the locked Python 3.13 environment that the lab's "Use a model
from the Hub" lesson uses to run CLIPSeg (`CIDAS/clipseg-rd64-refined`). It works on
Apple Silicon macOS or Linux. The lab never installs it for you.

The lesson's model process (`child.py`) and the script you can run yourself
(`clipseg_segment.py`) call the same function, `segment`, so they print the same
numbers. `segment` is the transformers example from the docstring of
`CLIPSegForImageSegmentation.forward` (transformers v4.57.6, `modeling_clipseg.py`
lines 1251 to 1269, kept in `pinned/`) with three changes:

1. the picture comes from a file on this computer, not from a web address;
2. `from_pretrained` reads the lab's model folder with `local_files_only=True` (and
   `use_safetensors=True` for the model), so nothing is fetched;
3. a sigmoid turns each logit into a score between 0 and 1, and a threshold decides
   which squares count as in the mask. The library's example stops at the logits.

## Install

The first `uv sync` downloads the locked packages (torch, transformers, Pillow and
their dependencies) from PyPI, and on Linux PyTorch from the PyTorch index
(`pyproject.toml` names it only for Linux). After that, everything runs offline.

```sh
cd examples/hub_models
uv sync --locked --python 3.13
```

The lab looks for this environment's Python at `examples/hub_models/.venv/bin/python`.
To use another, set `MODELLAB_HUB_MODELS_PYTHON` to its full path (a relative path is
refused) before starting the lab.

## Run it yourself

Download CLIPSeg on the lesson's card step first. The lesson shows the model folder's
path and these commands, from `reproduce.json`, with that path filled in:

```sh
cd examples/hub_models
uv sync --locked --python 3.13
uv run --locked --offline python clipseg_segment.py --model "<the lab's model folder>" --image "<your picture>" --phrase "a cat" --phrase "a remote" --phrase "a blanket" --threshold 0.5
```

The picture must be a PNG or JPEG of at most 4,096 pixels a side and 16,777,216
pixels in all. Give 1 to 4 phrases of 1 to 60 characters, each at most 77 tokens.
A longer phrase is refused rather than cut short.

The script prints one line per phrase: the highest score and its square (row and
column, 0 to 351), where that square's centre is in the picture's pixels, the mean
score, how many of the 352 × 352 squares score at least the threshold, the box around
their centres in the picture's pixels, and the lowest and highest logit. The score is
the model's output, not a measured probability that the thing is there.

## Tests

```sh
uv run --locked --offline pytest -q
```

The tests build a small CLIPSeg with random weights and a tokeniser written by the
test, so they need no download. To also run the real model, set
`MODELLAB_TEST_CLIPSEG_DIR` to the lab's downloaded model folder and
`MODELLAB_TEST_CLIPSEG_PICTURE` to the example picture.
