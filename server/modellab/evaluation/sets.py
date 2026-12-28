"""The test sets the lab keeps: `<data>/evaluation/sets/<id>.json`, one file per set.

A set is written whole through `safefs` (a temporary name, then a rename, made durable), so
a reader sees the old file or the new, never half of one, and nothing follows a link. Every
write is checked by `cases.check` first: a set that breaks a rule is refused with every
broken rule named and nothing is written. At most `cases.MAX_SETS` sets are kept.

**What the person can change and what only the lab writes.** A set's name, cases, prompts
and own judge prompts come from the page. Its `v`, `id`, `created` and `held_out_looks` are
the lab's: a change sends none of them, and a value sent for them is ignored. A case's
`source` and `edited` are the lab's as well: a case the page adds is `written`; a case whose
question, expected answer or kind changes is marked `edited` and stays so, since the
replies saved for its old text no longer apply to it.

**The held-out look counter.** `look` adds one to `held_out_looks` each time a held-out
figure is made for the person (the routes' held-out check is the only place one is). It
cannot be set or lowered from the page; deleting the set is the only way it goes, as the
design says. It is the set's own: the lab-wide count of looks at each held-out case, which
follows the case's question across sets and survives deleting them, is
`looks.LookLedger` (phase 5).
"""

import json
import re
import secrets
import threading
from collections.abc import Callable
from datetime import UTC, datetime

from modellab.downloads.safefs import UnsafeFile
from modellab.errors import LabError

from . import cases as case_sets
from .store import folder

FOLDER = "sets"
NAME = re.compile(r"([a-z0-9][a-z0-9-]{0,63})\.json\Z")
SHOWN_REFUSALS = 8  # refusals named in one message; the count of the rest is given
CASE_ID = re.compile(r"([th])(\d{1,6})\Z")
OWN = ("v", "id", "created", "held_out_looks")  # written only by the lab


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _missing(set_id: object) -> LabError:
    return LabError("evaluation_set_missing", f"There is no evaluation set {set_id!r}.",
                    "Refresh the page to see the sets kept now.", 404)


def _unsafe() -> LabError:
    return LabError("evaluation_folder", "The evaluation lesson's folder in the data folder is not a plain folder "
                    "(it may be a link), so the lab wrote nothing there.", "Remove the link or move it away.", 409)


def refused(checked: case_sets.Checked) -> LabError:
    """The refusal of a set that breaks a rule, naming each broken rule's field."""
    named = "; ".join(f"{r.field}: {r.message}" for r in checked.refusals[:SHOWN_REFUSALS])
    more = len(checked.refusals) - SHOWN_REFUSALS
    tail = f" (and {more} more)" if more > 0 else ""
    return LabError("evaluation_set_refused", f"This set cannot be kept: {named}{tail}.",
                    "Correct the fields named and save again.", 422)


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class SetStore:
    """The kept sets, read from and written to disk each time; one lock for every change."""

    def __init__(self, data_dir, scored: Callable[[str], set[str]] = lambda set_id: set(),
                 carry: Callable[[list[dict]], None] = lambda cases: None):
        self.data_dir = data_dir
        self.scored = scored  # the set's cases a scoring run has scored (or is scoring)
        self.carry = carry  # the lab-wide count's version 1 entries of these cases moved on (`LookLedger.carry`)
        self.lock = threading.RLock()

    # ---- reading ----

    def _folder(self, create: bool = False):
        try:
            return folder(self.data_dir, FOLDER, create=create)
        except UnsafeFile:
            raise _unsafe() from None

    def ids(self) -> list[str]:
        """The ids of every kept set, sorted; a temporary file a crash left is not a set."""
        try:
            with self._folder() as sets:
                return sorted(match.group(1) for name in sets.names() if (match := NAME.fullmatch(name)))
        except (FileNotFoundError, NotADirectoryError):
            return []

    def get(self, set_id: object) -> dict:
        """One set, whole, as kept. 404 when there is none or its file is not a set the check keeps."""
        if not isinstance(set_id, str) or not case_sets.ID.fullmatch(set_id):
            raise _missing(set_id)
        try:
            with self._folder() as sets, sets.open(f"{set_id}.json", "rb") as stream:
                raw = stream.read(case_sets.MAX_SET_BYTES + 1)
        except (OSError, LabError):  # missing, a link, not a plain file
            raise _missing(set_id) from None
        try:
            value = json.loads(raw) if len(raw) <= case_sets.MAX_SET_BYTES else None
        except (ValueError, RecursionError):
            value = None
        if not isinstance(value, dict) or value.get("id") != set_id or not case_sets.check(value).ok:
            raise LabError("evaluation_set_damaged", f"The evaluation set {set_id!r} is kept in a file the lab "
                           "cannot read as a set (it was changed outside the lab, or cut short).",
                           "Delete it from Storage, or put the file back as it was.", 409)
        return value

    def summary(self, value: dict) -> dict:
        """What the page lists for one set: its name, its parts' sizes, its prompts and looks."""
        checked = case_sets.check(value)
        return {"id": value["id"], "name": value["name"], "created": value["created"], "cases": len(value["cases"]),
                "tuning": checked.tuning, "held_out": checked.held_out,
                "prompts": [p["id"] for p in value["prompts"]], "own_judge_prompts": "judge_prompts" in value,
                "held_out_looks": value["held_out_looks"]}

    def summaries(self) -> list[dict]:
        """Every kept set's summary; a set that cannot be read is listed by id with its error."""
        found = []
        for set_id in self.ids():
            try:
                found.append(self.summary(self.get(set_id)))
            except LabError as error:
                found.append({"id": set_id, "error": {"code": error.code, "message": error.message}})
        return found

    # ---- writing ----

    def _write(self, value: dict) -> dict:
        checked = case_sets.check(value)
        if not checked.ok:
            raise refused(checked)
        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        with self._folder(create=True) as sets:
            sets.write(f"{value['id']}.json", raw, durable=True, strict=True)
        return value

    def _free_id(self, wanted: str) -> str:
        ids = set(self.ids())
        if wanted not in ids:
            return wanted
        for n in range(2, case_sets.MAX_SETS + 2):
            candidate = f"{wanted[:60]}-{n}"
            if candidate not in ids:
                return candidate
        raise self._full()

    def _full(self) -> LabError:
        return LabError("evaluation_sets_full", f"The lab keeps at most {case_sets.MAX_SETS} evaluation sets.",
                        "Delete a set in Storage first.", 409)

    def create(self, body: object) -> dict:
        """Make a set and keep it. `body` is one of:

        - `{"from": "garden"}`: the shipped garden set (40 tuning, 100 held-out), id `garden`
          (or `garden-2`, … when that is taken);
        - `{"from": "generated", "name", "template", "seed", "count", "held_out_seed"?,
          "held_out_count"?}`: `count` tuning cases drawn from a template with `seed` (and
          held-out ones when asked), with the starter prompts;
        - `{"name", "cases", "prompts", "judge_prompts"?}`: a set written on the page; every
          case is `written`.

        The lab gives the id (`s-` and 8 hex digits for the last two), `created` and
        `held_out_looks` 0."""
        if not isinstance(body, dict):
            raise LabError("evaluation_set_refused", "A set must be an object.", status=422)
        with self.lock:
            if len(self.ids()) >= case_sets.MAX_SETS:
                raise self._full()
            source = body.get("from")
            if source == "garden":
                value = case_sets.shipped_set(_now())
                value["id"] = self._free_id(value["id"])
            elif source == "generated":
                value = self._generated(body)
            elif source is None:
                value = {"v": case_sets.VERSION, "id": self._free_id(f"s-{secrets.token_hex(4)}"),
                         "name": body.get("name"), "created": _now(),
                         "cases": self._cases(body.get("cases"), None), "prompts": body.get("prompts"),
                         "held_out_looks": 0}
                if "judge_prompts" in body:
                    value["judge_prompts"] = body["judge_prompts"]
            else:
                raise LabError("evaluation_set_refused", "A set is made from the garden set (from: garden), "
                               "generated (from: generated) or written whole.", status=422)
            return self._write(value)

    def _generated(self, body: dict) -> dict:
        template, seed, count = body.get("template"), body.get("seed"), body.get("count")
        held_seed, held_count = body.get("held_out_seed"), body.get("held_out_count", 0)
        if template not in case_sets.template_ids():
            raise LabError("evaluation_set_refused", f"template: the templates are {', '.join(case_sets.template_ids())}.",
                           status=422)
        for field, value, low in (("seed", seed, 0), ("count", count, 1), ("held_out_count", held_count, 0)):
            if not _whole(value) or value < low:
                raise LabError("evaluation_set_refused", f"{field}: a whole number of at least {low}.", status=422)
        if held_count and (not _whole(held_seed) or held_seed < 0):
            raise LabError("evaluation_set_refused", "held_out_seed: a whole number of at least 0.", status=422)
        if count + held_count > case_sets.MAX_CASES:
            raise LabError("evaluation_set_refused", f"count: a set holds 1 to {case_sets.MAX_CASES} cases.", status=422)
        name = body.get("name")
        try:
            value = case_sets.drawn_set(self._free_id(f"s-{secrets.token_hex(4)}"), name, _now(), template,
                                        (seed, count), (held_seed, held_count) if held_count else None)
        except ValueError as error:
            raise LabError("evaluation_set_refused", f"count: {error}.", status=422) from None
        return value

    def _cases(self, sent: object, kept: dict | None) -> object:
        """The cases sent, with the lab's own `source` and `edited`: a case new to the set is
        `written`; a kept case whose question, expected answer or kind changed is `edited`."""
        if not isinstance(sent, list):
            return sent
        before = {c["id"]: c for c in (kept or {}).get("cases") or []}
        made = []
        for case in sent:
            if not isinstance(case, dict):
                made.append(case)
                continue
            old = before.get(case.get("id"))
            if old is None:
                made.append({**case, "source": "written", "edited": False})
                continue
            changed = any(case.get(name) != old.get(name) for name in ("question", "expected", "kind"))
            made.append({**case, "source": old["source"], "edited": bool(old["edited"] or changed)})
        return made

    def change(self, set_id: str, body: object) -> dict:
        """Keep a set's new name, cases, prompts and own judge prompts (left out: none of its
        own, so the shipped four are used). The lab's own fields stay as kept."""
        if not isinstance(body, dict):
            raise LabError("evaluation_set_refused", "A set must be an object.", status=422)
        with self.lock:
            kept = self.get(set_id)
            value = {name: kept[name] for name in OWN}
            value.update(name=body.get("name"), cases=self._cases(body.get("cases"), kept), prompts=body.get("prompts"))
            if body.get("judge_prompts") is not None:
                value["judge_prompts"] = body["judge_prompts"]
            self._parts_kept(kept, value["cases"])
            self.carry(kept["cases"])  # before an answer can change, so no earlier count is orphaned
            return self._write(value)

    def _parts_kept(self, kept: dict, sent: object) -> None:
        """Refuse moving a scored case to the other part. A held-out case moved to the tuning
        cases would show its saved outcome in the report without a look being counted; a
        tuning case moved to the held-out cases would be one whose outcome was already seen."""
        if not isinstance(sent, list):
            return
        before = {c["id"]: c["part"] for c in kept["cases"]}
        moved = [c["id"] for c in sent if isinstance(c, dict) and c.get("id") in before
                 and c.get("part") in case_sets.PARTS and c.get("part") != before[c["id"]]]
        if not moved:
            return
        scored = sorted(set(moved) & self.scored(kept["id"]))
        if scored:
            shown = ", ".join(scored[:SHOWN_REFUSALS]) + (f" (and {len(scored) - SHOWN_REFUSALS} more)"
                                                          if len(scored) > SHOWN_REFUSALS else "")
            raise LabError("evaluation_part_scored", f"Case{'s' if len(scored) > 1 else ''} {shown} "
                           f"{'have' if len(scored) > 1 else 'has'} been scored, so {'they keep their' if len(scored) > 1 else 'it keeps its'} "
                           "part: a held-out case moved to the tuning cases would show its outcome without a look "
                           "being counted, and a tuning case moved to the held-out cases has an outcome already seen.",
                           "Leave the part as it is, or add a new case with another question to the other part.", 422)

    def generate(self, set_id: str, template: object, seed: object, count: object, part: object) -> dict:
        """Add `count` cases drawn from a template with `seed` to the set's `part`, with new ids
        after the part's last (`t041`, …); a question the set already asks is drawn again."""
        if part not in case_sets.PARTS:
            raise LabError("evaluation_set_refused", "part: tuning or held-out.", status=422)
        if template not in case_sets.template_ids():
            raise LabError("evaluation_set_refused", f"template: the templates are {', '.join(case_sets.template_ids())}.",
                           status=422)
        if not _whole(seed) or seed < 0 or not _whole(count) or not 1 <= count <= case_sets.MAX_CASES:
            raise LabError("evaluation_set_refused", f"seed is a whole number of at least 0 and count 1 to "
                           f"{case_sets.MAX_CASES}.", status=422)
        with self.lock:
            kept = self.get(set_id)
            if len(kept["cases"]) + count > case_sets.MAX_CASES:
                raise LabError("evaluation_set_refused", f"count: the set holds {len(kept['cases'])} cases, and a set "
                               f"holds at most {case_sets.MAX_CASES}.", "Generate fewer, or delete some cases.", 422)
            try:
                drawn = case_sets.generate(template, seed, count, existing=[c["question"] for c in kept["cases"]])
            except ValueError as error:
                raise LabError("evaluation_set_refused", f"count: {error}.", status=422) from None
            prefix = "t" if part == "tuning" else "h"
            ids = {c["id"] for c in kept["cases"]}
            last = max([int(m.group(2)) for c in kept["cases"] if (m := CASE_ID.fullmatch(c["id"]))
                        and m.group(1) == prefix] or [0])
            added = []
            for case in drawn:
                last += 1
                while f"{prefix}{last:03d}" in ids:
                    last += 1
                ids.add(f"{prefix}{last:03d}")
                added.append({"id": f"{prefix}{last:03d}", **case, "part": part})
            return self._write({**kept, "cases": kept["cases"] + added})

    def look(self, set_id: str) -> int:
        """Count one look at the held-out cases; the new count."""
        with self.lock:
            kept = self.get(set_id)
            kept["held_out_looks"] += 1
            self._write(kept)
            return kept["held_out_looks"]
