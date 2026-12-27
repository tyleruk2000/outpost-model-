"""The lab's test adapter: a tiny adapter with Mistral's attention layout in small, made only
to show what an export and a deploy plan of one look like (lab-4gh.10, phase 3). It is not
a real model and was never trained.

Every number in it is worked out from integers: n / 16,384 with n a whole number from
-1,000 to 1,000, which float32 and float16 both hold exactly. So its files, and their
SHA-256, are the same on every machine, and the export's float16 rounding changes nothing.
(The phase 2 tests' adapter is drawn from a seeded random generator, whose numbers differ
between machines; this one is for whatever must be the same everywhere.)
"""
import hashlib
import struct

from . import export, peft_format

LAYERS = 2
HIDDEN = 64          # the query projection is HIDDEN x HIDDEN, as Mistral's is 4,096 x 4,096
VALUE = 32           # the value projection's outputs, as Mistral's are 1,024
RANK = 8
ALPHA = 16
NAME = "The lab's test adapter"
SOURCE_ID = "test-adapter"
STEP = 12
LABEL = "Example plan from the lab's test adapter, not a real model"


def _numbers(count: int, start: int) -> bytes:
    values = [((start + i) * 7919 % 2001 - 1000) / 16384 for i in range(count)]
    return struct.pack(f"<{count}f", *values)


def lab_tensors() -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    """Float32 tensors under the lab's own names, as its trainers save them."""
    found, start = {}, 0
    for layer in range(LAYERS):
        for module, outputs in (("q_proj", HIDDEN), ("v_proj", VALUE)):
            stem = f"base_model.model.model.layers.{layer}.self_attn.{module}"
            for half, shape in (("A", (RANK, HIDDEN)), ("B", (outputs, RANK))):
                count = shape[0] * shape[1]
                found[f"{stem}.lora_{half}.default.weight"] = ("F32", shape, _numbers(count, start))
                start += count
    return found


def adapter() -> export.LabAdapter:
    tensors = lab_tensors()
    saved = peft_format.write_safetensors({"adapter." + name: value for name, value in tensors.items()})
    return export.LabAdapter(
        source=dict(kind="fixture", name=NAME, id=SOURCE_ID, step=STEP, sha256=hashlib.sha256(saved).hexdigest()),
        base="Mistral 7B Instruct v0.2", base_repository="mistralai/Mistral-7B-Instruct-v0.2", rank=RANK,
        alpha=ALPHA, dropout=0.0, target_modules=("q_proj", "v_proj"), tensors=tensors)


def files(rules) -> dict[str, bytes]:
    """The two files an export of the test adapter writes, made in memory; nothing is written."""
    planned, _, _, checks = export.plan_files(adapter(), rules)
    failed = [check["id"] for check in checks if check["outcome"] == "fail"]
    if failed:
        raise ValueError(f"the test adapter fails {', '.join(failed)}")
    return planned
