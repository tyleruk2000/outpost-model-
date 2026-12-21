"""GPT-2 preparation of row-rule Hub datasets made at random by the real builder.

Each case puts a Hub dataset of random rows on the fixture Hub (`test_hub`), builds a
dataset of one or two of its splits and perhaps a pasted note through the lab, and
prepares it. The prepared documents must be the dataset's own text: each Hub entry its
rows joined by a blank line, and the documents cut where the manifest says giving back
each split's text exactly. Then, on a fresh copy each time, one stored field is changed
(a count, a length, a rule, a record's document number or position, a record dropped,
doubled, split, swapped or moved across the cut), and the records' digests and the
fingerprint are made again to agree with the change, so only the row rule's own checks
stand between the change and a prepared text: preparation must refuse with its message,
or prepare exactly the text it prepared before. It must never prepare a different text.
"""

import copy
import hashlib
import json
import random
import shutil
from dataclasses import asdict
from pathlib import Path

import pytest

import test_hub
from modellab.datasets import records, store
from modellab.datasets.store import load_split
from modellab.fine_tuning import gpt2_preparation as module
from test_hub import _info, hub_site, parquet, site, wait_built  # noqa: F401

SEP = records.SEPARATOR
REFUSAL = "Cannot reconstruct complete documents from this dataset."
BOUND = "Complete document preparation exceeds its byte or pretoken bound"
STRING = {"dtype": "string", "_type": "Value"}
CASES = 16


@pytest.fixture
def inline(monkeypatch, tmp_path):
    from modellab.datasets import builds

    def read(fn, options, **kwargs):
        kwargs["check_stop"]()
        out = tmp_path / f"reader-{len(list(tmp_path.glob('reader-*')))}"
        out.mkdir()
        fn([], out, lambda *a, **k: None, **options)
        return json.loads((out / "result.json").read_text())

    monkeypatch.setattr(builds, "read_split_in_child", read)


def _cell(rng: random.Random, long_left: list[int]) -> str:
    kind = rng.random()
    if kind < 0.05:
        return ""  # an empty row is skipped by the Hub reader
    if kind < 0.1 and long_left[0]:
        long_left[0] -= 1
        return "L" * (records.PASSAGE_CHARS + rng.randint(1, 3000))  # cut into two passages
    words = " ".join(rng.choice(["fox", "tide", "café", "🌙", "north", "a", "Ω"]) for _ in range(rng.randint(1, 30)))
    if kind < 0.3:
        return words + rng.choice(["\n\n", "\r\n\r\n", "\n\n\n"]) + words[::-1]  # a blank line inside one row
    if kind < 0.35:
        return rng.choice([" ", "\n", "\n\n"])  # whitespace is text
    return words


def _hub_dataset(rng: random.Random, name: str, monkeypatch) -> dict[str, list[str]]:
    long_left = [1]
    splits = {split: [_cell(rng, long_left) for _ in range(rng.choice([1, 1, 2, 3, rng.randint(4, 60)]))]
              for split in ("train", "validation")}
    dataset_id = f"lab/{name}"
    monkeypatch.setitem(test_hub.DATASETS, dataset_id, {"info": _info(dataset_id), "features": {"text": STRING},
                                                        "files": {s: [{"text": cells}] for s, cells in splits.items()}})
    for split, cells in splits.items():
        monkeypatch.setitem(test_hub._BYTES, (dataset_id, split, 0), parquet({"text": cells}))
    return splits


def _taken(cells: list[str], budget: int | None) -> list[str]:
    rows, written = [], 0
    for cell in cells:
        piece = cell.replace("\x00", "")
        if not piece:
            continue
        size = len(piece.encode()) + (2 if written else 0)
        if budget is not None and written + size > budget:
            break
        rows.append(piece)
        written += size
    return rows


def _prepared(data: Path, info) -> list[str]:
    with module.stage_documents(data, info.id, info.fingerprint, False, lambda: None) as receipt:
        return [document["text"] for document in receipt.payload()["documents"]]


def _split_texts(info, texts: list[str], rows_of: dict[int, list[str]]) -> dict[str, str]:
    parts = {"train": [], "val": []}
    for index, (entry, text) in enumerate(zip(info.files, texts, strict=True)):
        if "stored_documents" in entry:
            rows, train = rows_of[index], entry["stored_documents"]["train"]
            assert text == SEP.join(rows)
            parts["train"].append(SEP.join(rows[:train]))
            parts["val"].append(SEP.join(rows[train:]))
        else:
            cut = len(text) - int(len(text) * 0.1)
            parts["train"].append(text[:cut])
            parts["val"].append(text[cut:])
    return {split: SEP.join(found) for split, found in parts.items()}


def _rows_from_records(folder: Path, info) -> dict[int, list[str]]:
    """Each Hub entry's rows as its records hold them: training rows, then held-back rows
    (the empty held-back record of a one-row split is no row)."""
    found = {}
    for split in ("train", "val"):
        by_doc = {}
        for row in _rows(folder, info, split):
            by_doc.setdefault(row["doc_index"], []).append(row)
        documents = sorted(by_doc)
        at = 0
        for index, entry in enumerate(info.files):
            count = entry.get("stored_documents", {}).get(split, 1)
            if "stored_documents" in entry:
                texts = ["".join(part["text"] for part in by_doc[d]) for d in documents[at:at + count]]
                found.setdefault(index, []).extend(text for text in texts if text)
            at += count
    return found


# ---------------------------------------------------------------- changing one field


def _rows(folder: Path, info, split: str) -> list[dict]:
    return list(records.iter_rows(records.split_files(folder, info.data_files, split)))


def _rewrite(folder: Path, info, rows: dict[str, list[dict]]) -> None:
    """Write `rows` as the dataset's records and make the manifest's digests and
    fingerprint agree with them, as a careful forger would."""
    for path in list((folder / "data").iterdir()):
        path.unlink()
    results = {}
    for split, found in rows.items():
        writer = records.SplitWriter(folder / "data", split)
        for row in found:
            writer._row(row["text"], row["source"], row["doc"], row["doc_index"], row["position"])
        result = writer.close()
        text = records.read_split_text(records.split_files(folder, result["files"], split))
        result.update(chars=len(text), text_sha256=hashlib.sha256(text.encode()).hexdigest())
        results[split] = result
    stored = records.describe(results["train"], results["val"], module._cleaning_steps(info.cleaning), info.split_rule)
    for key, value in stored.items():
        setattr(info, key, value)
    info.train_chars, info.val_chars = results["train"]["chars"], results["val"]["chars"]


def _mutations(info, rows: dict[str, list[dict]]) -> list[tuple[str, object]]:
    """Every single change this test tries: (name, function changing info and rows)."""
    found = []
    hubs = [i for i, e in enumerate(info.files) if "stored_documents" in e]
    for i in hubs:
        for split in ("train", "val"):
            for delta in (-1, 1, 2, -10**9, 10**9):
                found.append((f"stored_documents[{i}].{split}{delta:+}",
                              lambda f, r, i=i, s=split, d=delta: f.files[i]["stored_documents"].__setitem__(s, f.files[i]["stored_documents"][s] + d)))
            found.append((f"stored_documents[{i}].{split}=True", lambda f, r, i=i, s=split: f.files[i]["stored_documents"].__setitem__(s, True)))
            found.append((f"stored_documents[{i}].{split}=float", lambda f, r, i=i, s=split: f.files[i]["stored_documents"].__setitem__(s, f.files[i]["stored_documents"][s] + 0.0)))
            found.append((f"stored_documents[{i}].{split}=str", lambda f, r, i=i, s=split: f.files[i]["stored_documents"].__setitem__(s, str(f.files[i]["stored_documents"][s]))))
        found.append((f"stored_documents[{i}] extra key", lambda f, r, i=i: f.files[i]["stored_documents"].__setitem__("test", 1)))
        found.append((f"stored_documents[{i}] a list", lambda f, r, i=i: f.files[i].__setitem__("stored_documents", list(f.files[i]["stored_documents"].values()))))
        found.append((f"chars[{i}]+1", lambda f, r, i=i: f.files[i].__setitem__("chars", f.files[i]["chars"] + 1)))
        found.append((f"chars[{i}]+1 both", lambda f, r, i=i: (f.files[i].__setitem__("chars", f.files[i]["chars"] + 1),
                                                                 f.files[i].__setitem__("source_chars", {str(f.files[i]["source"]): f.files[i]["chars"]}))))
        found.append((f"source_chars[{i}] int key", lambda f, r, i=i: f.files[i].__setitem__("source_chars", {f.files[i]["source"]: f.files[i]["chars"]})))
        found.append((f"source_chars[{i}] two keys", lambda f, r, i=i: f.files[i]["source_chars"].__setitem__("99", 0)))
        found.append((f"stored_rows[{i}]", lambda f, r, i=i: f.files[i].__setitem__("stored_rows", copy.deepcopy(f.files[i]["stored_documents"]))))
        found.append((f"drop stored_documents[{i}]", lambda f, r, i=i: f.files[i].pop("stored_documents")))
        found.append((f"source[{i}] to text", lambda f, r, i=i: f.sources[f.files[i]["source"]].__setitem__("type", "text")))
    for i, entry in enumerate(info.files):
        if "stored_documents" not in entry:
            found.append((f"note[{i}] gains row fields", lambda f, r, i=i: (f.files[i].__setitem__("stored_documents", {"train": 1, "val": 1}),
                                                                            f.files[i].__setitem__("source_chars", {str(f.files[i]["source"]): f.files[i]["chars"]}))))
    found.append(("rule loses hub_unit", lambda f, r: f.split_rule.pop("hub_unit")))
    found.append(("rule gains a key", lambda f, r: f.split_rule.__setitem__("extra", 1)))
    found.append(("rule ordinary", lambda f, r: setattr(f, "split_rule", dict(records.SPLIT_RULE))))
    if len(hubs) == 2:
        found.append(("swap counts of two Hub entries", lambda f, r: (
            f.files[hubs[0]].__setitem__("stored_documents", f.files[hubs[1]]["stored_documents"]),
            f.files[hubs[1]].__setitem__("stored_documents", f.files[hubs[0]]["stored_documents"]))))
        found.append(("swap paths of two Hub entries", lambda f, r: (
            f.files[hubs[0]].__setitem__("path", f.files[hubs[1]]["path"]),
            f.files[hubs[1]].__setitem__("path", f.files[hubs[0]]["path"]))))
    for split in ("train", "val"):
        n = len(rows[split])
        for k in range(n):
            found.append((f"{split}[{k}].doc_index+1", lambda f, r, s=split, k=k: r[s][k].__setitem__("doc_index", r[s][k]["doc_index"] + 1)))
            found.append((f"{split}[{k}].doc_index-1", lambda f, r, s=split, k=k: r[s][k].__setitem__("doc_index", r[s][k]["doc_index"] - 1)))
            found.append((f"{split}[{k}].position+1", lambda f, r, s=split, k=k: r[s][k].__setitem__("position", r[s][k]["position"] + 1)))
            found.append((f"{split}[{k}].position=0", lambda f, r, s=split, k=k: r[s][k].__setitem__("position", 0)))
            found.append((f"{split}[{k}] dropped", lambda f, r, s=split, k=k: r[s].pop(k)))
            found.append((f"{split}[{k}] twice", lambda f, r, s=split, k=k: r[s].insert(k, dict(r[s][k]))))
            found.append((f"{split}[{k}] empty after", lambda f, r, s=split, k=k: r[s].insert(k + 1, {**r[s][k], "text": "", "chars": 0,
                                                                                                       "position": r[s][k]["position"] + r[s][k]["chars"]})))
            found.append((f"{split}[{k}] empty row of its own", lambda f, r, s=split, k=k: r[s].insert(k + 1, {**r[s][k], "text": "", "chars": 0, "position": 0,
                                                                                                                "doc_index": r[s][k]["doc_index"] + 1})))
            found.append((f"{split}[{k}] text cut in two", lambda f, r, s=split, k=k: (
                r[s].insert(k + 1, {**r[s][k], "text": r[s][k]["text"][1:], "chars": r[s][k]["chars"] - 1, "position": r[s][k]["position"] + 1}),
                r[s][k].update(text=r[s][k]["text"][:1], chars=1)) if r[s][k]["chars"] > 1 else None))
            if k + 1 < n:
                found.append((f"{split}[{k}] and next swapped", lambda f, r, s=split, k=k: r[s].__setitem__(slice(k, k + 2), [r[s][k + 1], r[s][k]])))
    found.append(("last train row moved to val", lambda f, r: _move(f, r, "train")))
    found.append(("first val row moved to train", lambda f, r: _move(f, r, "val")))
    return found


def _move(info, rows, side) -> None:
    """Move one row across the cut and renumber both splits, the manifest agreeing."""
    hub = next(i for i, e in enumerate(info.files) if "stored_documents" in e)
    entry = info.files[hub]
    path = entry["path"]
    if side == "train":
        mine = [k for k, row in enumerate(rows["train"]) if row["doc"] == path]
        last = rows["train"][mine[-1]]["doc_index"]
        moving = [row for row in rows["train"] if row["doc"] == path and row["doc_index"] == last]
        rows["train"] = [row for row in rows["train"] if row not in moving]
        first = min(row["doc_index"] for row in rows["val"] if row["doc"] == path)
        at = next(k for k, row in enumerate(rows["val"]) if row["doc"] == path)
        rows["val"][at:at] = [{**row, "doc_index": first} for row in moving]
        for row in rows["val"][at + len(moving):]:
            row["doc_index"] += 1
        for row in rows["train"]:
            if row["doc_index"] > last:
                row["doc_index"] -= 1
        entry["stored_documents"] = {"train": entry["stored_documents"]["train"] - 1, "val": entry["stored_documents"]["val"] + 1}
    else:
        at = next(k for k, row in enumerate(rows["val"]) if row["doc"] == path)
        first = rows["val"][at]["doc_index"]
        moving = [row for row in rows["val"] if row["doc"] == path and row["doc_index"] == first]
        rows["val"] = [row for row in rows["val"] if row not in moving]
        for row in rows["val"]:
            if row["doc_index"] > first:
                row["doc_index"] -= 1
        mine = [k for k, row in enumerate(rows["train"]) if row["doc"] == path]
        end = mine[-1] + 1
        new = rows["train"][mine[-1]]["doc_index"] + 1
        for row in rows["train"][end:]:
            row["doc_index"] += 1
        rows["train"][end:end] = [{**row, "doc_index": new} for row in moving]
        entry["stored_documents"] = {"train": entry["stored_documents"]["train"] + 1, "val": entry["stored_documents"]["val"] - 1}


@pytest.mark.parametrize("seed", range(CASES))
def test_random_row_rule_datasets_prepare_to_their_own_text_and_refuse_any_one_change(lab, site, inline, monkeypatch, tmp_path, seed):
    rng = random.Random(seed)
    name = f"random-{seed}"
    splits = _hub_dataset(rng, name, monkeypatch)
    chosen = rng.choice([["train"], ["validation"], ["train", "validation"], ["validation", "train"]])
    budget = rng.choice([None, None, rng.randint(10, 400)])
    hub_sources = [{"type": "hub", "config": "default", "id": f"lab/{name}", "split": s, "column": "text",
                    **({"max_bytes": budget} if budget else {})} for s in chosen]
    note = {"type": "text", "title": "Field notes", "text": "The mast faces north east.\n\nThe radio sits by the door."}
    sources = list(hub_sources)
    if rng.random() < 0.6:
        sources.insert(rng.randint(0, len(sources)), note)
    cleaning = rng.choice([None, None, [{"name": "whitespace"}], [{"name": "min_length", "min_chars": 12}]])
    r = lab.client.post("/api/datasets", json={"name": name, "sources": sources, **({"cleaning": cleaning} if cleaning else {})})
    assert r.status_code == 200, r.text
    info = wait_built(lab, r.json()["id"])
    if info.status != "ready":
        # A split whose rows are all empty or past the budget gives no text: the build says so.
        # So does a split whose every row cleaning empties.
        assert (any(not _taken(splits[s], budget) for s in chosen) and info.error["code"] == "hub_no_text") or cleaning, info.error
        return
    assert info.split_rule == records.split_rule(hub_rows=True)
    folder = lab.data_dir / "datasets" / info.id
    rows_of = _rows_from_records(folder, info)
    for index, entry in enumerate(info.files):
        if "stored_documents" in entry and not cleaning:  # the rows the Hub split gave, in order
            assert rows_of[index] == _taken(splits[entry["path"].rsplit(", ", 1)[-1].rstrip(")")], budget)
    texts = _prepared(lab.data_dir, info)
    assert _split_texts(info, texts, rows_of) == {s: load_split(lab.data_dir, info.id, s) for s in ("train", "val")}

    # Now change one stored field, every way this test knows, each on a fresh copy.
    original = lab.data_dir / "datasets" / info.id
    outcomes = {}
    pristine = {s: _rows(original, info, s) for s in ("train", "val")}
    manifest = json.dumps(asdict(info), sort_keys=True)
    for label, change in _mutations(info, pristine):
        data = tmp_path / "mutated" / f"{len(outcomes)}"
        shutil.copytree(original, data / "datasets" / info.id)
        folder = data / "datasets" / info.id
        found = store.get_dataset(data, info.id)
        rows = copy.deepcopy(pristine)
        try:
            change(found, rows)
        except (IndexError, KeyError, StopIteration, ValueError):
            continue  # the change does not apply to this dataset
        if rows != pristine:
            _rewrite(folder, found, rows)
        else:  # the manifest alone changed: its fingerprint is made to agree too
            hashes = {name: split["text_sha256"] for name, split in found.splits.items()}
            found.fingerprint = records.fingerprint(hashes, module._cleaning_steps(found.cleaning), found.split_rule)
        (folder / "info.json").write_text(json.dumps(asdict(found)))
        try:
            again = _prepared(data, found)
        except ValueError as error:
            outcomes[label] = "refused"
            assert str(error).startswith((REFUSAL, BOUND)), (label, str(error))
            continue
        except Exception as error:  # noqa: BLE001 - any other refusal is reported by its kind
            outcomes[label] = f"refused ({type(error).__name__})"
            continue
        outcomes[label] = "same"
        assert again == texts, f"{label}: a changed dataset prepared to a different text"
        # Only a change that changes nothing, or cuts a row's text into one more passage,
        # may prepare: every other change breaks the row rule and must be refused.
        unchanged = rows == pristine and json.dumps(asdict(found), sort_keys=True) == manifest
        assert unchanged or label.endswith("text cut in two"), f"{label}: a dataset that breaks the row rule was prepared"
    assert outcomes and "refused" in outcomes.values()
