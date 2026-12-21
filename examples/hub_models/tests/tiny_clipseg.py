"""A random-weight CLIPSeg the tests can build in a second, with no download.

It has the real model's shape where the lesson depends on it: 352 x 352 pictures cut into
16 x 16 patches, the refined model's two-step transposed convolution (so the output is one
352 x 352 grid of logits per phrase), at most 77 tokens a phrase, and the real
`preprocessor_config.json` settings (`ViTImageProcessor`, 352 x 352, ImageNet mean and
standard deviation). Everything else is small: hidden sizes 32, two layers, seed 0.

The tokeniser files are written here rather than copied from the Hub (the real
`vocab.json` and `merges.txt` are 1.6 MB): a byte-level vocabulary of every byte with and
without the end-of-word mark, a few merges and the two special tokens, in the files and
format `CLIPTokenizer` reads. So every phrase tokenises, and a long one passes 77 tokens.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

PREPROCESSOR_CONFIG = {
    "do_normalize": True,
    "do_rescale": True,
    "do_resize": True,
    "image_mean": [0.485, 0.456, 0.406],
    "image_processor_type": "ViTImageProcessor",
    "image_std": [0.229, 0.224, 0.225],
    "processor_class": "CLIPSegProcessor",
    "resample": 2,
    "rescale_factor": 0.00392156862745098,
    "size": {"height": 352, "width": 352},
}

SPECIAL = {"bos_token": "<|startoftext|>", "eos_token": "<|endoftext|>",
           "unk_token": "<|endoftext|>", "pad_token": "<|endoftext|>"}

MERGES = [("c", "a"), ("ca", "t</w>"), ("r", "e"), ("o", "t"),
          ("b", "l"), ("a", "n"), ("k", "e"), ("ke", "t</w>")]


def _bytes_to_unicode() -> list[str]:
    """The byte-to-character table CLIP's tokeniser uses (as in `tokenization_clip.py`)."""
    printable = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
                 + list(range(ord("®"), ord("ÿ") + 1)))
    characters = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            characters.append(256 + extra)
            extra += 1
    return [chr(c) for c in characters]


def write_tokeniser(folder: Path) -> int:
    """Write the tokeniser and processor files; return the vocabulary's size."""
    alphabet = _bytes_to_unicode()
    tokens = alphabet + [c + "</w>" for c in alphabet]
    tokens += ["".join(pair) for pair in MERGES]
    tokens += [SPECIAL["bos_token"], SPECIAL["eos_token"]]
    vocab = {token: index for index, token in enumerate(dict.fromkeys(tokens))}
    (folder / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    merges = "#version: 0.2\n" + "".join(f"{a} {b}\n" for a, b in MERGES)
    (folder / "merges.txt").write_text(merges, encoding="utf-8")
    config = {"tokenizer_class": "CLIPTokenizer", "model_max_length": 77,
              "do_lower_case": True, "errors": "replace", **SPECIAL}
    (folder / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    (folder / "special_tokens_map.json").write_text(json.dumps(SPECIAL), encoding="utf-8")
    (folder / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR_CONFIG),
                                                      encoding="utf-8")
    return len(vocab)


def build(folder: Path) -> Path:
    """Write a tiny random CLIPSeg (safetensors only) and its processor files to `folder`."""
    import torch
    from transformers import CLIPSegConfig, CLIPSegForImageSegmentation

    folder.mkdir(parents=True, exist_ok=True)
    vocabulary = write_tokeniser(folder)
    text = {"vocab_size": vocabulary, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 2, "max_position_embeddings": 77,
            "bos_token_id": vocabulary - 2, "eos_token_id": vocabulary - 1,
            "pad_token_id": vocabulary - 1}
    vision = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
              "num_attention_heads": 2, "image_size": 352, "patch_size": 16}
    config = CLIPSegConfig(text_config=text, vision_config=vision, projection_dim=16,
                           extract_layers=[0, 1], reduce_dim=16, decoder_num_attention_heads=2,
                           decoder_intermediate_size=32, use_complex_transposed_convolution=True)
    torch.manual_seed(0)
    model = CLIPSegForImageSegmentation(config).eval()
    model.save_pretrained(folder, safe_serialization=True)
    return folder


def picture(path: Path, size: tuple[int, int] = (64, 48), *, format: str = "PNG",
            **save) -> Path:
    """A small picture with a gradient, so the model sees more than one colour."""
    from PIL import Image

    width, height = size
    image = Image.new("RGB", size)
    image.putdata([((x * 255) // max(width - 1, 1), (y * 255) // max(height - 1, 1), 90)
                   for y in range(height) for x in range(width)])
    image.save(path, format=format, **save)
    return path


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory) -> Path:
    return build(tmp_path_factory.mktemp("tiny-clipseg"))
