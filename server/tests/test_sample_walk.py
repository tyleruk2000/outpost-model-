"""The learning path's worked example holds for the built-in sample.

The learning path draws several lessons as one short phrase of the built-in sample on
its way through the lab: its pieces and IDs under the course's byte-pair tokeniser, the
sample's split, and the shapes and sizes of a Tiny model on that vocabulary. Those
pictures are fixed illustrations, not measurements of the learner's lab, so each number
in `web/src/content/sampleWalk.json` is recomputed here with the lab's own code.
"""

import json
import math
import os
from pathlib import Path

from conftest import fit_bpe_tokeniser
from modellab.datasets.store import VALIDATION_FRACTION, create_dataset, load_split
from modellab.kinds.gpt_kind import LEARNING_RATES
from modellab.model.gpt import GPT, PRESETS, GPTConfig
from modellab.tokenisers.store import load_tokeniser

WALK = Path(__file__).resolve().parents[2] / "web" / "src" / "content" / "sampleWalk.json"


def _computed(lab) -> dict:
    walk = json.loads(WALK.read_text(encoding="utf-8"))
    dataset = create_dataset(lab.data_dir, "Sample", None)
    info = fit_bpe_tokeniser(lab, dataset.id, walk["tokeniser"]["vocab_size"])
    tokeniser = load_tokeniser(lab.data_dir, info.id)
    train, val = load_split(lab.data_dir, dataset.id, "train"), load_split(lab.data_dir, dataset.id, "val")
    ids = tokeniser.encode(walk["phrase"])
    tiny = PRESETS["tiny"]
    model = GPT(GPTConfig(vocab_size=tokeniser.vocab_size, **tiny))
    parameters = sum(parameter.numel() for parameter in model.parameters())
    return {
        "phrase": walk["phrase"],
        "split": {"train_characters": len(train), "val_characters": len(val), "val_fraction": VALIDATION_FRACTION,
                  "train_tokens": len(tokeniser.encode(train)), "val_tokens": len(tokeniser.encode(val))},
        "tokeniser": {"type": "bpe", "vocab_size": tokeniser.vocab_size},
        "pieces": [{"id": id, "text": tokeniser.token_text(id)} for id in ids],
        "decoded": tokeniser.decode(ids),
        "tiny": {**tiny, "mlp_width": 4 * tiny["n_embd"], "learning_rate": LEARNING_RATES["tiny"],
                 "parameters": parameters, "weight_bytes": parameters * 4},
        "equal_chance_loss": round(math.log(tokeniser.vocab_size), 3),
    }


def test_the_learning_path_sample_walk_is_what_the_lab_computes(lab):
    computed = _computed(lab)
    if os.environ.get("MODELLAB_WRITE_SAMPLE_WALK") == "1":
        # After a deliberate change to the sample, the tokeniser or the Tiny preset: rewrite the
        # file, then read the learning path's pictures again before committing it.
        WALK.write_text(json.dumps(computed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    assert json.loads(WALK.read_text(encoding="utf-8")) == computed
