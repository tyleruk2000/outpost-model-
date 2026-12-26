"""The four tools the lab's MCP server offers, as `tools/list` describes them.

Each takes at most one id and only reads. Descriptions are a few plain sentences,
written for small models. Each tool's result is an object (MCP's structured content is
an object), so the two lists are wrapped: `{"runs": [...]}` and `{"datasets": [...]}`.
"""

from importlib import metadata

MODERN = "2026-07-28"  # stateless: every request carries its version in `_meta`
LEGACY = ("2025-11-25",)  # opens with `initialize`; answered without a session
VERSIONS = (MODERN, *LEGACY)

SERVER_INFO = {"name": "model-lab", "title": "Model lab", "version": metadata.version("modellab")}

INSTRUCTIONS = (
    "Model lab is a local app for learning how language models are trained. These tools only read: "
    "the settings and recorded losses of its training runs, and the sizes of its datasets. They never "
    "give dataset text or the name of a private dataset. When a tool says a record is not there, say so "
    "rather than guessing."
)

# The practice server, which the Agents lab calls in process over the authored practice
# records, names itself as practice, so its answers cannot be taken for the person's own.
PRACTICE_SERVER_INFO = {"name": "model-lab-practice", "title": "Model lab practice records",
                        "version": SERVER_INFO["version"]}

PRACTICE_INSTRUCTIONS = (
    "This server answers from Model lab's practice records: authored runs and datasets for learning, "
    "not the person's own runs or datasets. These tools only read: the settings and recorded losses of "
    "the practice runs, and the sizes of the practice datasets. They never give the name of a private "
    "dataset. When a tool says a record is not there, say so rather than guessing."
)

ANNOTATIONS = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}

_NO_ARGUMENTS = {"type": "object", "properties": {}, "additionalProperties": False}


def _one_id(name: str, description: str) -> dict:
    return {"type": "object", "properties": {name: {"type": "string", "description": description}},
            "required": [name], "additionalProperties": False}


_INT = {"type": "integer"}
_NUMBER = {"type": "number"}
_OPTIONAL_INT = {"type": ["integer", "null"]}
_OPTIONAL_NUMBER = {"type": ["number", "null"]}
_OPTIONAL_STRING = {"type": ["string", "null"]}

_RUN = {
    "id": {"type": "string", "description": "The run's id."},
    "kind": {**_OPTIONAL_STRING, "description": "What kind of model it trains, for example gpt."},
    "status": {**_OPTIONAL_STRING, "description": "queued, running, paused, stopped, finished, failed or interrupted."},
    "step": {**_OPTIONAL_INT, "description": "The last training step reported."},
    "total_steps": {**_OPTIONAL_INT, "description": "How many steps the run was set to train for."},
    "created_at": {**_OPTIONAL_STRING, "description": "When the run was made (ISO 8601)."},
    "dataset_id": {**_OPTIONAL_STRING, "description": "The id of the dataset it trains on."},
    "trained_on_private": {"type": "boolean",
                           "description": "True when it trained on private data, or when the lab cannot tell."},
}
_RUN_REQUIRED = list(_RUN)
_RUN_DETAIL = {
    **_RUN,
    "settings": {
        "type": "object",
        "description": "The run's numeric settings, the device and two ids, each only when the run has it.",
        "properties": {
            **{key: _NUMBER for key in ("n_layer", "n_head", "n_embd", "block_size", "batch_size", "learning_rate",
                                        "warmup_steps", "steps", "seed")},
            "device": {"type": "string"},
            "tokeniser_id": {"type": "string"}, "dataset_id": {"type": "string"},
        },
        "additionalProperties": False,
    },
    "checkpoints": {**_INT, "description": "How many full checkpoints are saved."},
    "evaluations": {
        "type": "array",
        "description": "Each evaluation in order (at most 100, evenly spaced, the first and last kept).",
        "items": {"type": "object", "properties": {"step": _OPTIONAL_INT, "train_loss": _OPTIONAL_NUMBER,
                                                   "val_loss": _OPTIONAL_NUMBER},
                  "required": ["step", "train_loss", "val_loss"], "additionalProperties": False},
    },
    "last_step_loss": {**_OPTIONAL_NUMBER, "description": "The training loss of the last step reported."},
    "error_code": {**_OPTIONAL_STRING, "description": "Why a failed run failed, as a short code."},
}

_DATASET = {
    "id": {"type": "string", "description": "The dataset's id."},
    "name": {**_OPTIONAL_STRING, "description": "Its name; null when the dataset is private."},
    "private": {"type": "boolean", "description": "True when the dataset is marked private."},
    "status": {**_OPTIONAL_STRING, "description": "ready, building or failed."},
    "train_chars": {**_OPTIONAL_INT, "description": "Characters in the training split."},
    "val_chars": {**_OPTIONAL_INT, "description": "Characters in the validation split."},
    "files": {**_OPTIONAL_INT, "description": "How many files it was read from."},
    "created_at": {**_OPTIONAL_STRING, "description": "When it was made (ISO 8601)."},
}
_DATASET_REQUIRED = list(_DATASET)
_COUNTS = ("passages_in", "passages_out", "chars_in", "chars_out", "changed", "dropped")
_DATASET_DETAIL = {
    **_DATASET,
    "source_types": {"type": "array", "items": {"type": "string"},
                     "description": "The kinds of source it was made from, for example folder or url."},
    "chars": {**_OPTIONAL_INT, "description": "Characters in the text read."},
    "words": {**_OPTIONAL_INT, "description": "Words in the text read."},
    "lines": {**_OPTIONAL_INT, "description": "Lines in the text read."},
    "split_rows": {"type": "object", "description": "Records in each split.",
                   "properties": {"train": _OPTIONAL_INT, "validation": _OPTIONAL_INT},
                   "additionalProperties": False},
    "cleaning": {
        "type": "array", "description": "Each cleaning step applied, with what it counted.",
        "items": {"type": "object", "properties": {"name": {"type": "string"}, **{k: _OPTIONAL_INT for k in _COUNTS}},
                  "required": ["name", *_COUNTS], "additionalProperties": False},
    },
}


def _object(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


DEFINITIONS: list[dict] = [
    {
        "name": "list_runs",
        "title": "List training runs",
        "description": (
            "List the lab's newest training runs, with each run's id, status, steps and dataset id. "
            "Returns up to 50 runs. Takes no arguments. "
            "It gives no losses: use get_run with an id to read a run's losses."
        ),
        "inputSchema": _NO_ARGUMENTS,
        "outputSchema": _object({"runs": {"type": "array", "items": _object(_RUN, _RUN_REQUIRED)}}, ["runs"]),
        "annotations": {"title": "List training runs", **ANNOTATIONS},
    },
    {
        "name": "get_run",
        "title": "Read one training run",
        "description": (
            "Read one training run's settings and its recorded validation losses. "
            "Takes one argument, run_id: the run's id. Use list_runs first to find ids."
        ),
        "inputSchema": _one_id("run_id", "The id of a run, as list_runs gives it."),
        "outputSchema": _object(_RUN_DETAIL, list(_RUN_DETAIL)),
        "annotations": {"title": "Read one training run", **ANNOTATIONS},
    },
    {
        "name": "list_datasets",
        "title": "List datasets",
        "description": (
            "List the lab's newest datasets, with each one's id, name and how many characters "
            "its training and validation splits hold. Returns up to 50 datasets. Takes no arguments. "
            "A private dataset is listed without its name."
        ),
        "inputSchema": _NO_ARGUMENTS,
        "outputSchema": _object({"datasets": {"type": "array", "items": _object(_DATASET, _DATASET_REQUIRED)}},
                                ["datasets"]),
        "annotations": {"title": "List datasets", **ANNOTATIONS},
    },
    {
        "name": "get_dataset",
        "title": "Read one dataset",
        "description": (
            "Read one dataset's counts: characters, words, lines, records per split and what each "
            "cleaning step did. It never gives the text. Takes one argument, dataset_id: the dataset's id. "
            "Use list_datasets first to find ids."
        ),
        "inputSchema": _one_id("dataset_id", "The id of a dataset, as list_datasets gives it."),
        "outputSchema": _object(_DATASET_DETAIL, list(_DATASET_DETAIL)),
        "annotations": {"title": "Read one dataset", **ANNOTATIONS},
    },
]

NAMES = [tool["name"] for tool in DEFINITIONS]
