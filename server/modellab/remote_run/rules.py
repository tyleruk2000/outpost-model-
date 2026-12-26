"""The dated record of Cloudflare's rules for adapters on Workers AI.

`workers_ai_rules.json` beside this file holds each fact word for word, with the page it
was read from and the date (26 December 2026). It was read once by hand; nothing in the
lab fetches it again. `load` refuses a record whose values are not held by the
quotations they name, so the numbers the checks use cannot drift from what was read.
"""
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path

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


def _require(condition, message):
    if not condition:
        raise ValueError(f"The Workers AI rules record is invalid: {message}.")


def load(path: Path = RULES_PATH) -> Rules:
    raw = Path(path).read_bytes()
    _require(len(raw) <= MAX_RULES_BYTES, "too large")
    record = json.loads(raw)
    _require(isinstance(record, dict) and record.get("version") == 1, "version")
    read, due = date.fromisoformat(record["read"]), date.fromisoformat(record["due"])
    _require(due > read, "due date")
    pages = record["pages"]
    _require(isinstance(pages, dict) and pages, "pages")
    for key, page in pages.items():
        _require(str(page.get("address", "")).startswith("https://developers.cloudflare.com/"), f"page {key}")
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
    _require(isinstance(values["max_rank"]["value"], int) and isinstance(values["max_file_bytes_exclusive"]["value"], int),
             "number values")
    for base in record["accepted_bases"]:
        names = base["facts"] + base["upstream_facts"] + base["model_type_facts"] + base["price_facts"]
        _require(all(fact in quotes for fact in names), f"{base.get('model_id')} facts")
        _require(any(quotes[fact] == "| LoRA | Yes |" for fact in base["facts"]), f"{base['model_id']} LoRA row")
        _require(base["upstream"] is None or base["upstream_facts"], f"{base['model_id']} upstream source")
        _require(base["model_type"] is None or base["model_type"] in values["model_types"]["value"],
                 f"{base['model_id']} model_type")
    for item in record["not_checked"]:
        _require(item["what"].strip() and item["why"].strip(), f"not_checked {item.get('id')}")
    return Rules(record, read, due)
