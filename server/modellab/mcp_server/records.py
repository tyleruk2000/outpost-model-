"""The records the MCP server's tools answer from, and what of them a tool may return.

Two sources have the same four read methods: `LabRecords`, the lab's own runs and
datasets read from the data folder with the stores' read-only paths, and
`PracticeRecords`, the authored records the Agents lab serves in process
(`agents/fixtures/practice_records.json`; nobody's runs).

What leaves the lab is decided here, by an allow-list: every field a tool returns is
named below with the type it must have, and anything else is dropped. So a field added
to a run or a dataset later is not served until it is listed. Never served: a dataset's
text or preview, file paths, source folders or addresses, labels or Hub ids, the word
and character counters (they reveal the text), error messages (they can hold paths),
evaluation samples, prompts, and the name of a private dataset. Nothing here writes.
"""

import json
import math
import re
from pathlib import Path
from typing import Protocol

from modellab.mcp_server.tools import PRACTICE_INSTRUCTIONS, PRACTICE_SERVER_INFO
from modellab.paths import PACKAGE

# The newest this many are listed; an evaluation history is thinned to at most this many.
MAX_LISTED = 50
MAX_EVALUATIONS = 100
MAX_NAME_CHARS = 200

RUN_FIELDS = frozenset({"id", "kind", "status", "step", "total_steps", "created_at", "dataset_id",
                        "trained_on_private"})
RUN_DETAIL_FIELDS = RUN_FIELDS | {"settings", "checkpoints", "evaluations", "last_step_loss", "error_code"}
DATASET_FIELDS = frozenset({"id", "name", "private", "status", "train_chars", "val_chars", "files", "created_at"})
DATASET_DETAIL_FIELDS = DATASET_FIELDS | {"source_types", "chars", "words", "lines", "split_rows", "cleaning"}

# A run's settings that are served: numbers, the device's name and two ids, each only
# when the run's config has it (names from `kinds/gpt_kind.py`). Everything else in a
# config (the sample prompt above all) stays in the lab.
_NUMBER_SETTINGS = ("n_layer", "n_head", "n_embd", "block_size", "batch_size", "learning_rate", "warmup_steps",
                    "steps", "seed")
_ID_SETTINGS = ("tokeniser_id", "dataset_id")
SETTING_KEYS = frozenset({*_NUMBER_SETTINGS, "device", *_ID_SETTINGS})
_DEVICES = frozenset({"auto", "cpu", "mps", "cuda"})  # `kinds/gpt_kind.py` DEVICES

_RUN_STATUSES = frozenset({"queued", "running", "paused", "stopped", "finished", "failed", "interrupted"})
_DATASET_STATUSES = frozenset({"ready", "building", "failed"})
# The kinds of source a dataset can be made from (`datasets/sources.py`), served by kind only.
_SOURCE_TYPES = ("folder", "upload", "text", "sample", "url", "public", "hub", "site", "outpost_mcp", "outpost",
                 "export", "zim")
# The cleaning steps (`datasets/cleaning.py` LABELS) and the counts served for each.
_CLEANING_STEPS = frozenset({"nfc", "control_characters", "invisible_characters", "whitespace", "exact_duplicates",
                             "min_length", "near_duplicates", "language"})
_CLEANING_COUNTS = ("passages_in", "passages_out", "chars_in", "chars_out", "changed", "dropped")

_LAB_ID = re.compile(r"[0-9a-f]{12}")
_PRACTICE_ID = re.compile(r"(?:run|ds|tok)-[a-z0-9]{1,16}")
_KIND = re.compile(r"[a-z][a-z0-9_]{0,39}")
_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ][0-9:.]{1,20}(?:Z|[+-]\d{2}:\d{2})?)?")


class Records(Protocol):
    """A source of records for the four tools; each answer is already projected."""

    def runs(self) -> list[dict]: ...
    def run(self, run_id: str) -> dict | None: ...
    def datasets(self) -> list[dict]: ...
    def dataset(self, dataset_id: str) -> dict | None: ...


# [excerpt: mcp_records_projection]
def _count(value) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _number(value) -> int | float | None:
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return value
    return None


def _match(pattern: re.Pattern, value) -> str | None:
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def _thinned(rows: list) -> list:
    """At most MAX_EVALUATIONS rows, evenly spaced, the first and last kept."""
    if len(rows) <= MAX_EVALUATIONS:
        return rows
    last = len(rows) - 1
    return [rows[round(i * last / (MAX_EVALUATIONS - 1))] for i in range(MAX_EVALUATIONS)]


def project_run(facts: dict, *, detail: bool, ids: re.Pattern) -> dict | None:
    """The fields of a run a tool may return, each checked for its type; None when the
    run's own id is not one of `ids`."""
    run_id = _match(ids, facts.get("id"))
    if run_id is None:
        return None
    out = {
        "id": run_id,
        "kind": _match(_KIND, facts.get("kind")),
        "status": facts.get("status") if facts.get("status") in _RUN_STATUSES else None,
        "step": _count(facts.get("step")),
        "total_steps": _count(facts.get("total_steps")),
        "created_at": _match(_TIME, facts.get("created_at")),
        "dataset_id": _match(ids, facts.get("dataset_id")),
        "trained_on_private": facts.get("trained_on_private") is True,
    }
    if not detail:
        return out
    given = facts.get("settings") if isinstance(facts.get("settings"), dict) else {}
    settings = {key: _number(given.get(key)) for key in _NUMBER_SETTINGS}
    settings["device"] = given.get("device") if given.get("device") in _DEVICES else None
    settings.update({key: _match(ids, given.get(key)) for key in _ID_SETTINGS})
    evaluations = [
        {"step": _count(row.get("step")), "train_loss": _number(row.get("train_loss")),
         "val_loss": _number(row.get("val_loss"))}
        for row in facts.get("evaluations") or [] if isinstance(row, dict)
    ]
    out.update(
        settings={key: value for key, value in settings.items() if value is not None},
        checkpoints=_count(facts.get("checkpoints")) or 0,
        evaluations=_thinned(evaluations),
        last_step_loss=_number(facts.get("last_step_loss")),
        error_code=_match(_CODE, facts.get("error_code")),
    )
    return out


def project_dataset(facts: dict, *, detail: bool, ids: re.Pattern) -> dict | None:
    """The fields of a dataset a tool may return; a private one's name is withheld."""
    dataset_id = _match(ids, facts.get("id"))
    if dataset_id is None:
        return None
    private = facts.get("private") is not False  # anything but an explicit False is private
    name = facts.get("name")
    if private or not isinstance(name, str):
        name = None
    else:
        name = "".join(c for c in name if c.isprintable())[:MAX_NAME_CHARS]
    out = {
        "id": dataset_id,
        "name": name,
        "private": private,
        "status": facts.get("status") if facts.get("status") in _DATASET_STATUSES else None,
        "train_chars": _count(facts.get("train_chars")),
        "val_chars": _count(facts.get("val_chars")),
        "files": _count(facts.get("files")),
        "created_at": _match(_TIME, facts.get("created_at")),
    }
    if not detail:
        return out
    types = facts.get("source_types") if isinstance(facts.get("source_types"), list) else []
    rows = facts.get("split_rows") if isinstance(facts.get("split_rows"), dict) else {}
    out.update(
        source_types=[kind for kind in _SOURCE_TYPES if kind in types],
        chars=_count(facts.get("chars")),
        words=_count(facts.get("words")),
        lines=_count(facts.get("lines")),
        split_rows={split: _count(rows.get(split)) for split in ("train", "validation")},
        cleaning=[
            {"name": step["name"], **{key: _count(step.get(key)) for key in _CLEANING_COUNTS}}
            for step in facts.get("cleaning") or []
            if isinstance(step, dict) and step.get("name") in _CLEANING_STEPS
        ],
    )
    return out
# [/excerpt]


def _newest(items: list[dict]) -> list[dict]:
    return sorted(items, key=lambda item: (item.get("created_at") or "", item["id"]), reverse=True)[:MAX_LISTED]


class PracticeRecords:
    """The authored practice records: five runs and three datasets, one of them private."""

    IDS = _PRACTICE_ID
    PATH = PACKAGE / "agents" / "fixtures" / "practice_records.json"
    # The practice server names itself as practice (`protocol` reads these; a source
    # without them is the lab's own server).
    SERVER_INFO = PRACTICE_SERVER_INFO
    INSTRUCTIONS = PRACTICE_INSTRUCTIONS

    def __init__(self) -> None:
        stored = json.loads(self.PATH.read_text(encoding="utf-8"))
        self._runs = {run["id"]: run for run in stored["runs"]}
        self._datasets = {dataset["id"]: dataset for dataset in stored["datasets"]}

    def runs(self) -> list[dict]:
        return _newest([p for f in self._runs.values() if (p := project_run(f, detail=False, ids=self.IDS))])

    def run(self, run_id: str) -> dict | None:
        facts = self._runs.get(run_id) if isinstance(run_id, str) else None
        return project_run(facts, detail=True, ids=self.IDS) if facts else None

    def datasets(self) -> list[dict]:
        return _newest([p for f in self._datasets.values() if (p := project_dataset(f, detail=False, ids=self.IDS))])

    def dataset(self, dataset_id: str) -> dict | None:
        facts = self._datasets.get(dataset_id) if isinstance(dataset_id, str) else None
        return project_dataset(facts, detail=True, ids=self.IDS) if facts else None


# Kinds whose privacy is in a record of their own, which `saved_steps_privacy` reads.
_OWN_PRIVACY_RECORD = frozenset({"embedding", "minilm", "gpt2_lora", "chat_tuning"})


def _trained_on_private(kind, config: dict, dataset_ids: tuple[set[str], set[str]]) -> bool:
    """Whether a run trained on private data, decided as Storage decides it
    (`storage_routes.saved_steps_privacy`: a text generator's recorded provenance, an
    encoder's corpus record, a fine-tune's inputs) or because the dataset it names is
    private now. When that cannot be told (a damaged record, or no record and a dataset
    that is not a public one now), it counts as private."""
    from modellab.storage_routes import saved_steps_privacy

    private_ids, public_ids = dataset_ids
    dataset_id = config.get("dataset_id")
    if saved_steps_privacy(kind, config)["private"] is not False or dataset_id in private_ids:
        return True
    if kind in _OWN_PRIVACY_RECORD:
        return False
    recorded = config.get("trained_on")
    if isinstance(recorded, dict):
        return recorded.get("dataset_private") is not False
    return dataset_id not in public_ids


def _run_facts(info, dataset_ids: tuple[set[str], set[str]], metrics: list[dict] | None) -> dict:
    """What `project_run` reads, from a stored run (`training.runs.RunInfo`) and, for one
    run, its metric rows. `dataset_ids` are the ids of the private and of the public
    datasets now."""
    config = info.config if isinstance(info.config, dict) else {}
    facts = {
        "id": info.id, "kind": info.kind, "status": info.status, "step": info.step,
        "total_steps": info.total_steps, "created_at": info.created_at, "dataset_id": config.get("dataset_id"),
        "trained_on_private": _trained_on_private(info.kind, config, dataset_ids),
    }
    if metrics is not None:
        steps = [row for row in metrics if row.get("type") == "run.step"]
        facts.update(
            settings=config,
            checkpoints=len(info.checkpoints),
            evaluations=[row for row in metrics if row.get("type") == "run.eval"],
            last_step_loss=steps[-1].get("loss") if steps else None,
            error_code=info.error.get("code") if isinstance(info.error, dict) else None,
        )
    return facts


def _dataset_facts(info) -> dict:
    """What `project_dataset` reads, from a stored dataset (`datasets.store.DatasetInfo`)."""
    stats = info.stats if isinstance(info.stats, dict) else {}
    splits = info.splits if isinstance(info.splits, dict) else {}
    cleaning = info.cleaning if isinstance(info.cleaning, dict) else {}
    return {
        "id": info.id, "name": info.name, "private": info.private, "status": info.status,
        "train_chars": info.train_chars, "val_chars": info.val_chars,
        "files": len(info.files) if isinstance(info.files, list) else None, "created_at": info.created_at,
        "source_types": [s.get("type") for s in info.sources or [] if isinstance(s, dict)],
        "chars": stats.get("chars"), "words": stats.get("words"), "lines": stats.get("lines"),
        "split_rows": {split: (splits.get(split) or {}).get("rows") for split in ("train", "validation")
                       if isinstance(splits.get(split), dict)},
        "cleaning": cleaning.get("steps") if isinstance(cleaning.get("steps"), list) else [],
    }


class LabRecords:
    """The lab's own runs and datasets under `data_dir`, read and never written."""

    IDS = _LAB_ID
    _UNREADABLE = (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError)

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)

    def _stored_runs(self) -> list:
        from modellab.training.runs import RunStore

        if not (self.data_dir / "runs").is_dir():
            return []
        return RunStore(self.data_dir).list(read_only=True)

    def _stored_datasets(self) -> list:
        from modellab.datasets.store import list_datasets

        if not (self.data_dir / "datasets").is_dir():
            return []
        return list_datasets(self.data_dir)

    def _dataset_ids(self) -> tuple[set[str], set[str]]:
        """The ids of the private datasets and of the public ones."""
        stored = self._stored_datasets()
        return ({info.id for info in stored if info.private is not False},
                {info.id for info in stored if info.private is False})

    def runs(self) -> list[dict]:
        dataset_ids = self._dataset_ids()
        projected = (project_run(_run_facts(info, dataset_ids, None), detail=False, ids=self.IDS)
                     for info in self._stored_runs())
        return _newest([run for run in projected if run])

    def run(self, run_id: str) -> dict | None:
        from modellab.errors import LabError
        from modellab.training.runs import RunStore

        if _match(self.IDS, run_id) is None:
            return None
        try:
            info = next((info for info in self._stored_runs() if info.id == run_id), None)
            if info is None:
                return None
            metrics = RunStore(self.data_dir).read_metrics(run_id)
            return project_run(_run_facts(info, self._dataset_ids(), metrics), detail=True, ids=self.IDS)
        except (LabError, *self._UNREADABLE):
            return None

    def datasets(self) -> list[dict]:
        projected = (project_dataset(_dataset_facts(info), detail=False, ids=self.IDS)
                     for info in self._stored_datasets())
        return _newest([dataset for dataset in projected if dataset])

    def dataset(self, dataset_id: str) -> dict | None:
        from modellab.datasets.store import read_dataset
        from modellab.errors import LabError

        if _match(self.IDS, dataset_id) is None or not (self.data_dir / "datasets").is_dir():
            return None
        try:
            info = read_dataset(self.data_dir, dataset_id)
            if info.id != dataset_id:
                return None
            return project_dataset(_dataset_facts(info), detail=True, ids=self.IDS)
        except (LabError, *self._UNREADABLE):
            return None
