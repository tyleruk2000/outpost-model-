"""Browser grading: turn a person's draft grades into a new, checked label version.

A saved bundle never changes. Grading in the browser keeps a draft beside the bundle it
started from (`embedding_corpora/drafts/<bundle>.json`), and saving publishes a new
bundle through the same `attach` validator and `publish` writer as a label-only JSONL
import. Readiness for training is `corpus._eligible` itself, never a second copy of it.
"""

import json
import threading
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Annotated, Literal

from pydantic import AfterValidator, BeforeValidator, Field, ValidationError

from modellab.errors import LabError

from .corpus import (
    MAX_QUERIES, MAX_QUERY_BYTES, SPLITS, Evidence, FamilyId, Frozen, Judgement, PassageId,
    Query, QueryId, _as_tuple, _eligible, _utf8_text, attach, canonical, inventory_digest,
    inventory_passage_ids, invalid, normalise, sha, settings_from,
)
from .store import _folder, _relabel_versions, collection, publish, read_bounded, require_bundle_id

DRAFTS = "drafts"
MAX_DRAFT_BYTES = 8 * 1024 * 1024
BROWSER = Evidence(kind="reviewed", label="Graded in the lab's browser editor")
NO_ANSWER_NOTE = "Every passage in this question's inventory was graded below 2 in the browser editor."
Grade = Annotated[int, Field(ge=0, le=3)]
# One draft file per bundle is read, compared and replaced under this lock, so two tabs
# cannot both write over the revision they started from.
_DRAFT_LOCK = threading.RLock()


def _question_text(value: str) -> str:
    _utf8_text(value, MAX_QUERY_BYTES)
    if not value.strip():
        raise ValueError("Write the question before grading it.")
    return value


class DraftQuestion(Frozen):
    """One question as the person left it: an existing ID, or `draft-…` for a new one."""

    id: QueryId
    text: Annotated[str, AfterValidator(_question_text)]
    family_id: FamilyId
    grades: dict[PassageId, Grade]


class Draft(Frozen):
    version: Literal[1] = 1
    questions: Annotated[tuple[DraftQuestion, ...], BeforeValidator(_as_tuple), Field(max_length=MAX_QUERIES)]


def read_draft(value) -> Draft:
    try:
        return Draft.model_validate(value)
    except ValidationError:
        raise invalid("invalid_grading_draft", "The grading draft has missing or invalid fields.",
                      "Reload the grading view; it starts again from the saved draft or version.") from None


def draft_from_bundle(bundle) -> Draft:
    """The starting draft: every saved question with exactly its saved grades."""
    grades = defaultdict(dict)
    for label in bundle.judgements:
        grades[label.query_id][label.passage_id] = label.grade
    return Draft(questions=tuple(DraftQuestion(id=q.id, text=q.text, family_id=q.family_id, grades=grades[q.id])
                                 for q in bundle.queries))


def _new_id(text):
    # Stable for the same wording, and the validator refuses two questions with the same
    # normalised text, so two new questions cannot be given one ID.
    return "q-" + sha(normalise(text).encode("utf-8"))[:16]


def build_labels(base, draft: Draft):
    """Return (queries, judgements, changes) for the draft, before any validation.

    An unchanged question keeps its saved record and grade rows exactly. A changed one
    gets the next version; a grade the person left as it was keeps its original source,
    and a grade set here is recorded as `reviewed` by the browser editor.
    """
    families = {f.id: f for f in base.families}
    saved = {q.id: q for q in base.queries}
    old_grades = defaultdict(dict)
    for label in base.judgements:
        old_grades[label.query_id][label.passage_id] = label
    seen = set()
    queries, judgements = [], []
    changes = {"added": [], "changed": [], "unchanged": 0}
    for item in draft.questions:
        if item.id in seen:
            raise invalid("invalid_grading_draft", "The draft names one question twice.")
        seen.add(item.id)
        family = families.get(item.family_id)
        if family is None:
            raise invalid("invalid_grading_draft", f"The family {item.family_id!r} is not in this corpus.",
                          "Choose one of the corpus's own families; families and splits are fixed when it is prepared.")
        old = saved.get(item.id)
        if old is None and not item.id.startswith("draft-"):
            raise invalid("invalid_grading_draft", "A question in the draft is not in the version it started from.",
                          "Reload the grading view to start again from the saved draft or version.")
        if old is not None and (old.text != item.text or old.family_id != item.family_id):
            raise invalid("invalid_grading_draft", "Saved question text and families cannot be changed here.",
                          "Add a new question with the new wording instead.")
        inventory = old.inventory if old else "split"
        allowed = inventory_passage_ids(base.passages, inventory, family.split)
        if not set(item.grades) <= set(allowed):
            raise invalid("embedding_grade_outside_inventory",
                          "A grade names a passage outside this question's passages.",
                          "A held-back question can only be graded against passages of its own split.")
        before = {pid: label.grade for pid, label in old_grades[item.id].items()} if old else {}
        if old is not None and before == item.grades:
            queries.append(old)
            judgements.extend(old_grades[item.id].values())
            changes["unchanged"] += 1
            continue
        query_id = old.id if old else _new_id(item.text)
        version = old.version + 1 if old else 1
        count, size = len(item.grades), len(allowed)
        coverage = "complete" if count == size else "unknown" if count == 0 else "partial"
        answered = any(grade >= 2 for grade in item.grades.values())
        if answered:
            status, source = "known_answer", old.answer_source if old and old.answer_status == "known_answer" else None
        elif old is not None and old.answer_status == "declared_no_answer":
            status, source = "declared_no_answer", old.answer_source
        elif coverage == "complete":
            status, source = "declared_no_answer", BROWSER.model_copy(update={"note": NO_ANSWER_NOTE})
        else:
            status, source = "undetermined", None
        queries.append(Query(id=query_id, version=version, corpus_id=base.corpus_id, family_id=family.id,
                             split=family.split, text=item.text, inventory=inventory,
                             inventory_sha256=inventory_digest(allowed), coverage=coverage,
                             answer_status=status, answer_source=source,
                             use=old.use if old else ("train_example" if family.split == "train" else "evaluation")))
        for pid, grade in sorted(item.grades.items()):
            kept = old_grades[item.id].get(pid)
            judgements.append(Judgement(query_id=query_id, query_version=version, passage_id=pid, grade=grade,
                                        source=kept.source if kept and kept.grade == grade else BROWSER))
        record = {"id": query_id, "text": item.text, "added": sorted(set(item.grades) - set(before)),
                  "changed": sorted(p for p in set(item.grades) & set(before) if item.grades[p] != before[p]),
                  "removed": sorted(set(before) - set(item.grades))}
        if old is None:
            changes["added"].append(record)
        else:
            changes["changed"].append({**record, "version_from": old.version, "version_to": version})
    if missing := set(saved) - seen:
        raise invalid("invalid_grading_draft", f"The draft leaves out {len(missing)} saved question(s).",
                      "Questions cannot be removed here; reload the grading view.")
    return queries, judgements, changes


def readiness(base, queries, judgements):
    """What the trainer would receive, decided by the corpus's own `_eligible` rule."""
    passages = {p.id: p for p in base.passages}
    flagged = {(n.family_a, n.family_b) for n in base.near_matches}
    by_query = defaultdict(list)
    for label in judgements:
        by_query[label.query_id].append(label)
    rows = []
    for query in queries:
        labels = by_query[query.id]
        options = _eligible(query, labels, passages, flagged)
        training = query.use == "train_example" and query.split == "train"
        zeros = sorted(j.passage_id for j in labels if j.grade == 0)
        if not training:
            status = "held_back" if query.split != "train" else "not_training"
        elif not options.positive_ids:
            status = "needs_answer"
        elif not options.negative_ids:
            status = "needs_unrelated"
        else:
            status = "ready"
        rows.append({"id": query.id, "status": status,
                     "positive_ids": list(options.positive_ids), "negative_ids": list(options.negative_ids),
                     "zero_not_usable_ids": [p for p in zeros if p not in options.negative_ids] if training else []})
    ready = [row for row in rows if row["status"] == "ready"]
    positives = sum(len(row["positive_ids"]) for row in ready)
    negatives = sum(len(row["negative_ids"]) for row in ready)
    return {"questions": rows, "trainer": {
        "training_questions": sum(row["status"] not in ("held_back", "not_training") for row in rows),
        "ready_questions": len(ready), "positives": positives, "negatives": negatives,
        "pairs": positives + negatives}}


def summary(base, queries, judgements):
    """Grade counts per split, ungraded counts and questions without a useful passage."""
    splits = {s: Counter({"0": 0, "1": 0, "2": 0, "3": 0, "ungraded": 0, "questions": 0}) for s in SPLITS}
    graded = Counter(j.query_id for j in judgements)
    split_of = {q.id: q.split for q in queries}
    for label in judgements:
        splits[split_of[label.query_id]][str(label.grade)] += 1
    for query in queries:
        size = len(inventory_passage_ids(base.passages, query.inventory, query.split))
        splits[query.split]["ungraded"] += size - graded[query.id]
        splits[query.split]["questions"] += 1
    answered = {j.query_id for j in judgements if j.grade >= 2}
    return {"splits": {s: dict(c) for s, c in splits.items()},
            "without_positive": [q.id for q in queries if q.id not in answered]}


def check(base, draft: Draft):
    """Build, measure and validate the draft without publishing anything."""
    queries, judgements, changes = build_labels(base, draft)
    result = {"readiness": readiness(base, queries, judgements), "summary": summary(base, queries, judgements),
              "changes": changes, "id_map": {item.id: query.id for item, query in zip(draft.questions, queries)},
              "problem": None}
    if not changes["added"] and not changes["changed"]:
        result["problem"] = {"code": "embedding_grades_unchanged", "message": "Nothing has changed since this version.",
                             "hint": "Set or change a grade, or add a question, before saving a new version."}
        return result, None
    try:
        _relabel_versions(base, queries, judgements)
        bundle = attach(settings_from(base.header), base.header.label, True, base.corpus_id, base.families,
                        base.sources, base.passages, base.near_matches, queries, judgements)
    except LabError as error:
        result["problem"] = {"code": error.code, "message": error.message, "hint": error.hint}
        return result, None
    return result, bundle


@contextmanager
def drafts_dir(data_dir, create=False):
    with collection(data_dir, create) as owned, _folder(owned, DRAFTS, create) as folder:
        yield folder


def load_draft(data_dir, bundle_id):
    """The saved draft for this bundle, when it was saved and its revision, or None."""
    name = f"{require_bundle_id(bundle_id)}.json"
    try:
        with drafts_dir(data_dir) as folder:
            if folder.lstat(name) is None:
                return None
            raw = read_bounded(folder, name, MAX_DRAFT_BYTES)
    except FileNotFoundError:
        return None
    try:
        stored = json.loads(raw.decode("utf-8"))
        revision = stored.get("revision", 1)
        if stored.get("base_bundle_id") != bundle_id or type(revision) is not int or revision < 1:
            raise ValueError()
        return read_draft(stored["draft"]), stored["saved_at"], revision
    except (ValueError, KeyError, TypeError, AttributeError, LabError):
        raise invalid("grading_draft_unreadable", "The saved grading draft for this version could not be read.",
                      f"Move embedding_corpora/drafts/{name} aside to start again from the saved version.", 409) from None


def _require_revision(data_dir, bundle_id, revision):
    stored = load_draft(data_dir, bundle_id)
    current = stored[2] if stored else 0
    if revision != current:
        raise invalid("grading_draft_changed",
                      "This draft was changed in another tab or window after this one opened it.",
                      "Reload the grading view to carry on from the latest draft. The change made here was not saved.",
                      409)
    return current


def save_draft(data_dir, base, draft: Draft, revision: int):
    """Replace this bundle's draft whole, only if it is still the revision the caller last saw.

    Returns when it was saved and its new revision. It is written to a temporary name, then renamed.
    """
    with _DRAFT_LOCK:
        current = _require_revision(data_dir, base.bundle_id, revision)
        saved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        raw = canonical({"base_bundle_id": base.bundle_id, "corpus_id": base.corpus_id, "saved_at": saved_at,
                         "revision": current + 1, "draft": draft.model_dump(mode="json")})
        with drafts_dir(data_dir, create=True) as folder:
            folder.write(f"{base.bundle_id}.json", raw, durable=True)
    return saved_at, current + 1


def discard_draft(data_dir, bundle_id, revision: int | None = None):
    """Remove only the draft; the saved version is never touched.

    With a revision, a draft changed since the caller last saw it is refused, not removed.
    """
    with _DRAFT_LOCK:
        if revision is not None:
            _require_revision(data_dir, bundle_id, revision)
        try:
            with drafts_dir(data_dir) as folder:
                folder.unlink(f"{require_bundle_id(bundle_id)}.json")
        except FileNotFoundError:
            pass


def save_version(data_dir, base, draft: Draft):
    """Publish the draft as a new bundle; the base bundle and its file stay as they were."""
    result, bundle = check(base, draft)
    if bundle is None:
        problem = result["problem"]
        raise LabError(problem["code"], problem["message"], problem["hint"], 409)
    publish(data_dir, bundle)
    with _DRAFT_LOCK:
        stored = load_draft(data_dir, base.bundle_id)
        if stored is not None and stored[0] == draft:
            discard_draft(data_dir, base.bundle_id)  # Its whole content is now the new version.
            stored = None
    return bundle, {**result, "revision": stored[2] if stored else 0}
