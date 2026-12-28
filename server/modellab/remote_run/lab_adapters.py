"""The adapters the lab can make, each from its fixed recipe, and the smallest real path.

Every number here is read from the recipe in the code that trains it, or worked out from
those shapes; none is measured. A saved adapter of each kind is held to its recipe by
that kind's own saved-file checks (`tuning/chat_saved.py`, `fine_tuning/qwen_saved.py`,
`fine_tuning/gpt2_checkpoint.py`, `model_tree/build.py`), so phase 1 does not open files.
"""
import json

from modellab.fine_tuning.gpt2_checkpoint import RECIPE_JSON as GPT2_RECIPE_JSON
from modellab.fine_tuning.qwen_saved import ADAPTER_ELEMENTS as QWEN_ADAPTER_ELEMENTS
from modellab.tuning.chat_lesson_contract import RECIPE as CHAT_RECIPE

from .eligibility import AdapterFacts

_GPT2 = json.loads(GPT2_RECIPE_JSON)
# The model tree's choices and adapted layers (`model_tree/build.py` RANKS, `model/lora.py`
# ADAPTED_LAYERS), repeated here so that listing kinds does not import PyTorch; a test checks them.
MODEL_TREE_RANKS = (1, 2, 4, 8)
MODEL_TREE_LAYERS = ("attn.qkv", "attn.proj")

QWEN_RECIPE = AdapterFacts(
    base="Qwen3-0.6B", base_repository="Qwen/Qwen3-0.6B",
    rank=(CHAT_RECIPE["adapter"]["r"],), target_modules=tuple(CHAT_RECIPE["adapter"]["target_modules"]),
    number_type=CHAT_RECIPE["dtype"], tensor_bytes=QWEN_ADAPTER_ELEMENTS * 4,
    size_note=(f"{QWEN_ADAPTER_ELEMENTS:,} numbers (28 layers × 8 × ((1,024 + 2,048) + (1,024 + 1,024))), "
               "4 bytes each, as the chat lesson's recipe checks."))

GPT2_RECIPE = AdapterFacts(
    base="GPT-2", base_repository=None, rank=(_GPT2["rank"],), target_modules=tuple(_GPT2["target_modules"]),
    number_type=_GPT2["dtype"], tensor_bytes=None,
    size_note="Depends on the GPT-2 copy the operator configures; not worked out, because the base already refuses.")

MODEL_TREE_RECIPE = AdapterFacts(
    base="The lab's own GPT", base_repository=None, rank=MODEL_TREE_RANKS, target_modules=MODEL_TREE_LAYERS,
    number_type="float32", tensor_bytes=None,
    size_note="Depends on the size of the model it was grown from; not worked out, because the base already refuses.")

# The smallest real path (design, "The short answer first"): a rank-8 adapter on the
# smallest base Workers AI accepts adapters for, trained in float32 and exported in float16
# (phase 4, `examples/standard_tools/mistral_lora/`). The shapes were read from the pinned
# files' own headers on 28 December 2026 (32 layers; q_proj 4,096 × 4,096 and v_proj
# 1,024 × 4,096, as outputs × inputs), and a test reads them again where the files are present.
MISTRAL_ELEMENTS = 32 * 8 * ((4096 + 4096) + (4096 + 1024))
MISTRAL_PATH = AdapterFacts(
    base="Mistral 7B Instruct v0.2", base_repository="mistralai/Mistral-7B-Instruct-v0.2",
    rank=(8,), target_modules=("q_proj", "v_proj"), number_type="float32 as trained; float16 in the export",
    tensor_bytes=MISTRAL_ELEMENTS * 2,
    size_note=(f"{MISTRAL_ELEMENTS:,} numbers (32 layers × 8 × ((4,096 + 4,096) + (4,096 + 1,024))), 2 bytes each in "
               "the export, from the shapes in the downloaded files' headers."))
MISTRAL_KIND = dict(id="mistral", name="Mistral adapter",
                    made_in="Train → Run elsewhere, after downloading Mistral 7B (14.5 GB) and running the training command",
                    link="/train/run-elsewhere", facts=MISTRAL_PATH)


def lab_kinds() -> list[dict]:
    """Every kind of adapter the lab can train today, where it is made, and its recipe."""
    return [
        dict(id="chat_lesson", name="Chat lesson adapter", made_in="Train → Fine-tune a chat model",
             link="/train/chat-tuning", facts=QWEN_RECIPE),
        dict(id="own_qwen", name="Own chat examples adapter", made_in="Train → Fine-tune a saved model → Own chat examples for Qwen",
             link="/train/fine-tune?origin=qwen", facts=QWEN_RECIPE),
        dict(id="gpt2", name="GPT-2 adapter", made_in="Train → Fine-tune a saved model → Supported local pretrained model (GPT-2; off until the owner switches it on)",
             link="/train/fine-tune?origin=local", facts=GPT2_RECIPE),
        dict(id="model_tree", name="Model tree adapter", made_in="Model tree, from a finished fine-tune of the lab's GPT",
             link="/model-tree", facts=MODEL_TREE_RECIPE),
        MISTRAL_KIND,
    ]


def smallest_path() -> dict:
    return dict(MISTRAL_KIND, name="A Mistral adapter")
