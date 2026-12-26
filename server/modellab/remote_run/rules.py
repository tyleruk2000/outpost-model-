"""The dated record of Cloudflare's rules for adapters on Workers AI.

`workers_ai_rules.json` beside this file holds each fact word for word, with the page it
was read from and the date (26 December 2026). It was read once by hand; nothing in the
lab fetches it again. `load` refuses a record whose values (and accepted bases' names)
are not written in the quotations they name, so changing a value or a quotation alone is
refused. Changing both together is not caught here: only rereading the page catches that.
Each page also names the saved copy its quotations were checked against (file, SHA-256,
bytes); the copies are kept outside the repository, and one opt-in test in
`tests/test_remote_run_rules.py` checks them where they are.
"""
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re

RULES_PATH = Path(__file__).with_name("workers_ai_rules.json")
MAX_RULES_BYTES = 256 * 1024
_VALUES = ("max_rank", "max_file_bytes_exclusive", "file_names", "model_types", "max_adapters",
           "free_neurons_per_day", "usd_per_1000_neurons", "api_base")


@dataclass(frozen=True)
class Rules:
    record: dict
    read: date
    due: date

    def fact(self, fact_id: str) -> dict:
        for fact in self.record["facts"]:
            if fact["id"] == fact_id:
                return fact
        raise KeyError(fact_id)

    def value(self, name: str):
        return self.record["values"][name]["value"]

    @property
    def max_rank(self) -> int:
        return self.value("max_rank")

    @property
    def max_file_bytes_exclusive(self) -> int:
        return self.value("max_file_bytes_exclusive")

    @property
    def file_names(self) -> tuple[str, ...]:
        return tuple(self.value("file_names"))

    @property
    def model_types(self) -> tuple[str, ...]:
        return tuple(self.value("model_types"))

    @property
    def max_adapters(self) -> int:
        return self.value("max_adapters")

    @property
    def accepted_bases(self) -> list[dict]:
        return self.record["accepted_bases"]

    def accepted(self, repository: str | None) -> dict | None:
        """The accepted Workers AI model whose recorded upstream weights are `repository`, if any."""
        if repository is None:
            return None
        return next((base for base in self.accepted_bases if base["upstream"] == repository), None)

    def summary(self, today: date) -> dict:
        """What the screen shows of the record: all of it, and whether it is due for a fresh check."""
        return {**self.record, "overdue": today > self.due}


# Each page names the saved copy its quotations were checked against (not kept in the
# repository): a file name in the saved folder (one folder deep at most), SHA-256, length.
_SAVED_FILE = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*(/[A-Za-z0-9_-][A-Za-z0-9._-]*)?")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _require(condition, message):
    if not condition:
        raise ValueError(f"The Workers AI rules record is invalid: {message}.")


def _whole(value) -> bool:
    return type(value) is int and value > 0


def _words(value) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) and item for item in value)


# How each value must be written in its quotation. `contains` must be exactly this, so a
# value changed without its quotation (or a quotation without its value) is refused.
_WRITTEN = {
    "max_rank": lambda v: [str(v)] if _whole(v) else None,
    "max_file_bytes_exclusive": lambda v: [f"< {v // 10**6}MB"] if _whole(v) and v % 10**6 == 0 else None,
    "file_names": lambda v: [f"`{name}`" for name in v] if _words(v) else None,
    "model_types": lambda v: [f"`{name}`" for name in v] if _words(v) else None,
    "max_adapters": lambda v: [f"{v} LoRA adapters"] if _whole(v) else None,
    "free_neurons_per_day": lambda v: [f"{v:,} Neurons per day"] if _whole(v) else None,
    "usd_per_1000_neurons": lambda v: [f"${v} per 1,000 Neurons"] if isinstance(v, str) and v else None,
    "api_base": lambda v: [v] if isinstance(v, str) and v.startswith("https://") else None,
}


def load(path: Path = RULES_PATH) -> Rules:
    raw = Path(path).read_bytes()
    _require(len(raw) <= MAX_RULES_BYTES, "too large")
    record = json.loads(raw)
    _require(isinstance(record, dict) and record.get("version") == 1, "version")
    read, due = date.fromisoformat(record["read"]), date.fromisoformat(record["due"])
    _require(due > read, "due date")
    pages = record["pages"]
    _require(isinstance(pages, dict) and pages, "pages")
    _require(isinstance(record.get("saved_copies"), str) and record["saved_copies"].strip(), "saved copies")
    copies = set()
    for key, page in pages.items():
        _require(str(page.get("address", "")).startswith("https://developers.cloudflare.com/"), f"page {key}")
        copy = page.get("saved_copy")
        _require(isinstance(copy, dict) and set(copy) == {"file", "sha256", "bytes"}
                 and isinstance(copy["file"], str) and _SAVED_FILE.fullmatch(copy["file"])
                 and isinstance(copy["sha256"], str) and _SHA256.fullmatch(copy["sha256"])
                 and _whole(copy["bytes"]), f"page {key} saved copy")
        _require(copy["file"] not in copies, f"page {key} saved copy named twice")
        copies.add(copy["file"])
    quotes = {}
    for fact in record["facts"]:
        _require(fact["page"] in pages, f"fact {fact.get('id')} page")
        _require(isinstance(fact["quote"], str) and fact["quote"].strip(), f"fact {fact.get('id')} quote")
        _require(fact["id"] not in quotes, f"fact {fact['id']} repeated")
        quotes[fact["id"]] = fact["quote"]
    values = record["values"]
    _require(set(values) == set(_VALUES), "values")
    for name, value in values.items():
        _require(value["facts"] and all(fact in quotes for fact in value["facts"]), f"{name} facts")
        held = " ".join(quotes[fact] for fact in value["facts"])
        _require(value["contains"] and all(part in held for part in value["contains"]), f"{name} is not in its quotation")
        _require(_WRITTEN[name](value["value"]) == value["contains"], f"{name} differs from its quotation")
    for base in record["accepted_bases"]:
        names = base["facts"] + base["upstream_facts"] + base["model_type_facts"] + base["price_facts"]
        _require(all(fact in quotes for fact in names), f"{base.get('model_id')} facts")
        _require(any(quotes[fact] == "| LoRA | Yes |" for fact in base["facts"]), f"{base['model_id']} LoRA row")
        _require(base["upstream"] is None or base["upstream_facts"], f"{base['model_id']} upstream source")
        # Each name the checks use must be written in the quotations it rests on.
        _require(any(f"`{base['model_id']}`" in quotes[fact] for fact in base["facts"]), f"{base['model_id']} model id")
        _require(base["upstream"] is None or any(f"`{base['upstream']}`" in quotes[fact] for fact in base["upstream_facts"]),
                 f"{base['model_id']} upstream is not in its quotation")
        _require(base["model_type"] is None or any(f'"model_type": "{base["model_type"]}"' in quotes[fact]
                                                   for fact in base["model_type_facts"]),
                 f"{base['model_id']} model_type is not in its quotation")
        _require(base["model_type"] is None or base["model_type"] in values["model_types"]["value"],
                 f"{base['model_id']} model_type")
    for item in record["not_checked"]:
        _require(item["what"].strip() and item["why"].strip(), f"not_checked {item.get('id')}")
    return Rules(record, read, due)
