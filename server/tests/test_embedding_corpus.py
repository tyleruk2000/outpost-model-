"""Corpus preparation through the public routes and the frozen bundle reader."""

import json

import pytest


API = "/api/embeddings/bundles"


def body(response, status=200):
    assert response.status_code == status, response.text
    return response.json()


def export(client, bundle_id, confirm_private=False):
    return client.post(f"{API}/{bundle_id}/export", json={"confirm_private": confirm_private})


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def rows(raw):
    return [json.loads(line) for line in raw.splitlines()]


def post_jsonl(client, data):
    return client.post(f"{API}/import-jsonl", content=data,
                       headers={"Content-Type": "application/x-ndjson"})


def test_authored_round_trip_and_exact_lookup(lab, tmp_path):
    from conftest import running_lab

    authored = body(lab.client.post(f"{API}/authored"))
    bundle_id = authored["bundle_id"]
    detail = body(lab.client.get(f"{API}/{bundle_id}"))
    assert detail["counts"]["passages"] == 15
    assert detail["counts"]["queries"] == 8
    assert detail["counts"]["judgements"] == 120
    assert [detail["splits"][s]["families"] for s in ("train", "validation", "final")] == [3, 2, 2]
    lookup = body(lab.client.post(f"{API}/{bundle_id}/exact-lookup", json={"text": " BRINE-410 "}))
    assert lookup["mode"] == "exact_id"
    matches = lookup["matches"]
    assert len(matches) == 2
    assert {x["source_path"].split("/")[-1] for x in matches} == {"primer.md", "checklist.md"}
    assert body(lab.client.post(f"{API}/{bundle_id}/exact-lookup",
                                json={"text": "prime the brine pump"}))["matches"] == []
    canonical = export(lab.client, bundle_id)
    assert canonical.status_code == 200
    assert canonical.headers["cache-control"] == "no-store"
    header, *records = rows(canonical.content)
    with running_lab(tmp_path / "second-lab") as second:
        changed_order = [{**header}, *(dict(reversed(list(row.items()))) for row in records[::-1])]
        imported = body(post_jsonl(second.client, jsonl(changed_order)))
        assert imported["corpus_id"] == authored["corpus_id"]
        assert imported["bundle_id"] == bundle_id
        assert export(second.client, bundle_id).content == canonical.content
        assert body(second.client.post(f"{API}/{bundle_id}/exact-lookup",
                                      json={"text": matches[0]["id"]}))["matches"] == [matches[0]]


def test_changed_local_boundary_cannot_use_old_preview_or_labels(lab, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    sample = source / "local.md"
    sample.write_text("# Field notes\n\n" + "café meadow " * 110, encoding="utf-8")
    selection = {"kind": "local", "root": str(source), "max_chunk_bytes": 768}
    preview = body(lab.client.post(f"{API}/preview", json=selection))
    saved = body(lab.client.post(f"{API}/prepare", json={
        **selection, "expected_corpus_id": preview["corpus_id"],
    }))
    passages = body(lab.client.get(f"{API}/{saved['bundle_id']}/passages"))["items"]
    labelled_passage = min(passages, key=lambda p: p["id"])
    question = label_record(saved, passages, family_id="local", coverage="partial")
    labelled = body(post_jsonl(lab.client, jsonl([
        labels_header(saved), question, grade(question, labelled_passage, 0),
    ])))
    variant = {**selection, "previous_bundle_id": labelled["bundle_id"], "max_chunk_bytes": 512}
    changed = body(lab.client.post(f"{API}/preview", json=variant))
    assert changed["corpus_id"] != preview["corpus_id"]
    assert changed["comparison"]["new_passages"] > 0
    assert changed["comparison"]["invalidated_judgements"] == 1
    refused = body(lab.client.post(f"{API}/prepare", json={
        **variant, "expected_corpus_id": preview["corpus_id"],
    }), 409)
    assert refused["error"]["code"] == "corpus_changed"
    assert len(body(lab.client.get(API))["items"]) == 2
    updated = body(lab.client.post(f"{API}/prepare", json={
        **variant, "expected_corpus_id": changed["corpus_id"],
    }))
    assert updated["counts"]["judgements"] == 0
    assert body(lab.client.get(f"{API}/{labelled['bundle_id']}"))["counts"]["judgements"] == 1
    header = labels_header(updated, corpus_id=saved["corpus_id"])
    failure = body(post_jsonl(lab.client, jsonl([header])), 409)["error"]
    assert failure["code"] == "corpus_changed" and updated["corpus_id"] in failure["message"]
    assert sample.is_file()


def test_stage_resolves_all_allowed_paths_before_one_blob_is_read(monkeypatch):
    from modellab.embeddings import outpost_docs
    from modellab.embeddings.corpus import sha

    def metadata(path, raw):
        return {"path": path, "oid": outpost_docs._git_oid(raw), "bytes": len(raw), "sha256": sha(raw)}

    allowed = [metadata("docs/one.md", b"# A\n\nAn allowed body."),
               metadata("LICENSE", b"Example notice\n")]
    protected = metadata("docs/private.md", b"This fixture must never be opened.")
    allowed_raw = dict(zip((m["oid"] for m in allowed), (b"# A\n\nAn allowed body.", b"Example notice\n")))
    selection = {"retained_files": allowed[:1], "source": {"licence": allowed[1]}}
    calls = []

    def fake_git(args, limit):
        calls.append(args)
        if args[0] == "ls-tree":
            assert args == ("ls-tree", "--full-tree", "-lz", outpost_docs.PIN, "--", "docs/one.md", "LICENSE")
            return b"".join(f"100644 blob {m['oid']} {m['bytes']}\t{m['path']}\0".encode() for m in allowed)
        assert args[:2] == ("cat-file", "blob") and args[2] != protected["oid"]
        assert args[2] in allowed_raw
        assert limit == len(allowed_raw[args[2]])
        return allowed_raw[args[2]]

    assert outpost_docs._selected_blobs(fake_git, selection) == {
        "docs/one.md": allowed_raw[allowed[0]["oid"]], "LICENSE": allowed_raw[allowed[1]["oid"]],
    }
    assert [call[0] for call in calls] == ["ls-tree", "cat-file", "cat-file"]

    def unsafe_tree(args, limit):
        assert args[0] == "ls-tree"
        return b"".join(f"120000 blob {m['oid']} {m['bytes']}\t{m['path']}\0".encode() for m in allowed)

    from modellab.errors import LabError
    with pytest.raises(LabError, match="pinned Outpost Git objects"):
        outpost_docs._selected_blobs(unsafe_tree, selection)


def test_outpost_missing_stage_has_exact_local_command_and_no_repo_input(lab):
    missing = body(lab.client.post(f"{API}/preview", json={"kind": "outpost_docs"}), 409)["error"]
    assert missing["code"] == "embedding_outpost_not_staged"
    assert missing["hint"].endswith("stage-outpost --repo <trusted-local-checkout>")
    body(lab.client.post(f"{API}/preview", json={"kind": "outpost_docs", "repo": "/tmp"}), 422)


def label_record(summary, passages, **changes):
    from modellab.embeddings.corpus import inventory_digest

    query = {"type": "query", "id": "user-question", "version": 1, "corpus_id": summary["corpus_id"],
             "family_id": "brine-pump", "split": "train", "text": "Is there a spare battery?",
             "inventory": "all", "inventory_sha256": inventory_digest(p["id"] for p in passages),
             "coverage": "unknown", "answer_status": "undetermined", "answer_source": None,
             "use": "evaluation"}
    return {**query, **changes}


AUTHOR = {"kind": "reviewed", "label": "An intentionally explicit test grade"}


def grade(query, passage, value, source=AUTHOR):
    return {"type": "judgement", "query_id": query["id"], "query_version": query["version"],
            "passage_id": passage["id"], "grade": value, "source": source}


def labels_header(base, **changes):
    return {"type": "labels", "version": 1, "base_bundle_id": base["bundle_id"],
            "corpus_id": base["corpus_id"], **changes}


def prepare_local(client, source, **changes):
    selection = {"kind": "local", "root": str(source), **changes}
    preview = body(client.post(f"{API}/preview", json=selection))
    saved = body(client.post(f"{API}/prepare", json={**selection, "expected_corpus_id": preview["corpus_id"]}))
    return preview, saved


def authored_rows(lab):
    authored = body(lab.client.post(f"{API}/authored"))
    return authored, rows(export(lab.client, authored["bundle_id"]).content)


def test_private_relabel_lacks_implicit_zero_and_retains_explicit_no_answer(lab, tmp_path):
    from conftest import running_lab
    from modellab.embeddings import load_pair_bundle
    from modellab.embeddings.corpus import digest

    base, full = authored_rows(lab)
    passages = [r for r in full if r["type"] == "passage"]
    queries = [r for r in full if r["type"] == "query"]
    jam = next(q for q in queries if q["id"] == "chart-jam-warning")
    answer_source = {"kind": "independent_human", "label": "Submitter declared an independent review",
                     "note": "Owner annotation beta"}
    no_rows = {**jam, "version": 2, "coverage": "unknown", "answer_source": answer_source}
    all_zero = label_record(base, passages, id="all-zero", coverage="complete",
                            answer_status="declared_no_answer", answer_source=AUTHOR)
    unknown = label_record(base, passages, id="unknown")
    partial = label_record(base, passages, id="partial", coverage="partial",
                           text="Were the spare lifejackets taken to the shed?")
    all_zero["text"] = "Is the shed locking latch painted purple?"
    unknown["text"] = "Is the spare lantern under the desk?"
    labels = [labels_header(base), no_rows, all_zero, unknown, partial, grade(partial, passages[0], 1)]
    labels += [grade(all_zero, p, 0) for p in passages]
    private = body(post_jsonl(lab.client, jsonl(labels)))
    private_id = private["bundle_id"]
    assert private_id != base["bundle_id"] and private["private"] is True
    assert private["corpus_id"] == base["corpus_id"]
    assert body(lab.client.get(f"{API}/{base['bundle_id']}"))["private"] is False
    assert body(export(lab.client, private_id), 409)["error"]["code"] == "embedding_export_confirmation"
    ref = f"{API}/{private_id}/queries"
    query = body(lab.client.get(f"{ref}/{jam['id']}"))
    assert query["answer_source"] == answer_source
    assert query["answer_status"] == "declared_no_answer"
    assert query["judgements"] == [] and query["judged_count"] == 0 < query["inventory_count"]
    assert query["eligible_positive_ids"] == query["eligible_negative_ids"] == []
    complete = body(lab.client.get(f"{ref}/all-zero"))
    assert complete["coverage"] == "complete" and {j["grade"] for j in complete["judgements"]} == {0}
    assert body(lab.client.get(f"{ref}/partial"))["judged_count"] == 1
    assert body(lab.client.get(f"{ref}/unknown"))["answer_status"] == "undetermined"

    canonical = export(lab.client, private_id, True).content
    snapshot = load_pair_bundle(lab.data_dir, private_id)
    assert isinstance(snapshot.sources, tuple) and isinstance(snapshot.passages[0].ranges, tuple)
    header, *records = rows(canonical)
    private_queries = [r for r in records if r["type"] == "query"]
    private_grades = [r for r in records if r["type"] == "judgement"]
    forged = {**header, "private": False, "bundle_id": "pair_" + digest(
        "pair", corpus_id=header["corpus_id"], label=header["label"], private=False,
        queries=private_queries, judgements=private_grades,
    )}
    with running_lab(tmp_path / "other-lab") as second:
        refused = body(post_jsonl(second.client, jsonl([forged, *records])), 400)
        assert refused["error"]["code"] == "embedding_private_required"
        assert body(second.client.get(API))["items"] == []
        assert body(post_jsonl(second.client, canonical)) == private
        assert export(second.client, private_id, True).content == canonical


def test_authored_train_retains_both_valid_priming_alternatives(lab):
    base, _ = authored_rows(lab)
    href = f"{API}/{base['bundle_id']}"
    question = body(lab.client.get(f"{href}/queries/prime-brine-pump"))
    catalogue = {p["id"]: p for p in question["inventory_passages"]}
    positives = {catalogue[p]["source_path"].rsplit("/", 1)[-1] for p in question["eligible_positive_ids"]}
    assert positives == {"primer.md", "checklist.md"}
    negatives = [catalogue[p] for p in question["eligible_negative_ids"]]
    assert len(negatives) == 4
    assert {p["family_id"] for p in negatives} == {"river-radio", "roof-vent"}
    assert all(p["split"] == "train" for p in negatives)
    assert body(lab.client.get(f"{href}/queries?split=final&limit=1"))["next_after"] == "mark-wet-arrivals"
    assert body(lab.client.get(f"{href}/queries?split=final&limit=1&after=mark-wet-arrivals"))["items"][0]["id"] == "place-filter-pads"


@pytest.mark.parametrize("mutation, expected", [
    ("invalid_grade", "invalid_embedding_record"),
    ("boolean_grade", "invalid_embedding_record"),
    ("bad_query_version", "invalid_embedding_judgement"),
    ("foreign_passage", "invalid_embedding_judgement"),
    ("unproven_noanswer", "invalid_embedding_answer"),
    ("unproven_known", "invalid_embedding_answer"),
    ("unsupported_complete", "invalid_embedding_coverage"),
    ("unsupported_partial", "invalid_embedding_coverage"),
    ("duplicate_grade", "duplicate_embedding_record"),
    ("duplicate_query", "duplicate_embedding_query"),
    ("old_label_version", "embedding_query_version"),
    ("missing_source_note_identity", "invalid_embedding_record"),
])
def test_bad_label_import_does_not_publish(lab, mutation, expected):
    base, full = authored_rows(lab)
    passages = [r for r in full if r["type"] == "passage"]
    query = label_record(base, passages)
    judgement = grade(query, passages[0], 0)
    records = [labels_header(base), query, judgement]
    if mutation == "invalid_grade":
        judgement["grade"] = 4
    elif mutation == "boolean_grade":
        judgement["grade"] = False
    elif mutation == "bad_query_version":
        judgement["query_version"] = 2
    elif mutation == "foreign_passage":
        judgement["passage_id"] = "pas_" + "f" * 64
    elif mutation == "unproven_noanswer":
        query["answer_status"] = "declared_no_answer"
    elif mutation == "unproven_known":
        query["answer_status"] = "known_answer"
    elif mutation == "unsupported_complete":
        query["coverage"] = "complete"
    elif mutation == "unsupported_partial":
        query["coverage"] = "partial"
        records.pop()
    elif mutation == "duplicate_grade":
        records.append(judgement)
    elif mutation == "duplicate_query":
        records.append({**query, "id": "copy", "text": f"   {query['text'].upper()}  "})
    elif mutation == "old_label_version":
        original = next(r for r in full if r.get("id") == "prime-brine-pump")
        records = [labels_header(base), {**original, "text": "Different question"}]
    elif mutation == "missing_source_note_identity":
        judgement["source"] = {"kind": "reviewed"}
    assert body(post_jsonl(lab.client, jsonl(records)), 400)["error"]["code"] == expected
    assert body(lab.client.get(API))["items"] == [base]
    assert len(list((lab.data_dir / "embedding_corpora" / "bundles").iterdir())) == 1


@pytest.mark.parametrize("raw", [
    b"", b"[]", b'{"type":"bundle","type":"labels"}\n', b'{"number":NaN}\n',
    b'{"number":1e999}\n', b"\xff\n", b"\t\n",
])
def test_bad_jsonl_fails_without_creating_collection(lab, raw):
    assert body(post_jsonl(lab.client, raw), 400)["error"]["code"] == "invalid_embedding_jsonl"
    assert not (lab.data_dir / "embedding_corpora").exists()


def test_utf8_extract_preserves_exact_bytes_and_skips_markdown_blocks(lab, tmp_path):
    root = tmp_path / "origin"
    root.mkdir()
    raw = ("\ufeff---\r\ncover: front\r\n---\r\n# Étage\r\n\r\n  études BRINE-410  \r\n"
           "seconde ligne\r\n\r\n> quoted BRINE-999\r\n"
           "```python\r\n## fenced\r\nprint('BRINE-999')\r\n```\r\n"
           "<div>\r\n## hidden HTML heading\r\nbody BRINE-999\r\n</div>\r\n"
           "![image](hidden.png)\r\n\r\n  fin 🌊  \r\n\r\n## Chapitre\r\n\r\n"
           + "纜" * 300 + "\r\n").encode("utf-8")
    (root / "référence.md").write_bytes(raw)
    _, result = prepare_local(lab.client, root, max_chunk_bytes=512)
    href = f"{API}/{result['bundle_id']}"
    parts = body(lab.client.get(f"{href}/passages"))["items"]
    assert len(parts) == 3
    primary = next(p for p in parts if p["heading_path"] == ["Étage"])
    measured = body(lab.client.get(f"{href}/passages/{primary['id']}?confirm_private=true"))  # a local corpus is private
    assert measured["text"] == "études BRINE-410  \r\nseconde ligne\n\nfin 🌊"
    assert measured["exact_keys"] == ["BRINE-410"]
    excerpt = measured["excerpt"]
    assert excerpt["text"].encode() == raw[excerpt["byte_start"]:excerpt["byte_end"]]
    assert "\n\n".join(raw[a:b].decode("utf-8") for a, b in measured["ranges"]) == measured["text"]
    whole = rows(export(lab.client, result["bundle_id"], True).content)
    assert next(r for r in whole if r["type"] == "source")["text"].encode() == raw
    ranges = [r["ranges"][0] for r in whole if r.get("heading_path") == ["Étage", "Chapitre"]]
    assert sum(b - a for a, b in ranges) == 900
    assert all(b - a <= 512 and raw[a:b].decode() for a, b in ranges)


def test_whole_code_boundaries_and_split_scope(lab, tmp_path):
    root = tmp_path / "codes"
    root.mkdir()
    (root / "codes.txt").write_text(
        "BRINE-410. ÉBRINE-409 fooBRINE-408 BRINE-407z `BRINE-406` BRINE-401_extra "
        "DRAFT_BRINE-405 SUB-BRINE-404 -BRINE-403 BRINE-402-!\n", encoding="utf-8")
    _, built = prepare_local(lab.client, root)
    href = f"{API}/{built['bundle_id']}/exact-lookup"
    for code in ("BRINE-410", "BRINE-406", "DRAFT_BRINE-405", "SUB-BRINE-404"):
        assert len(body(lab.client.post(href, json={"text": code}))["matches"]) == 1
    for code in ("BRINE-409", "BRINE-408", "BRINE-407", "BRINE-401", "BRINE-405", "BRINE-404",
                 "BRINE-403", "BRINE-402", "brine-410", "word BRINE-410"):
        assert body(lab.client.post(href, json={"text": code}))["matches"] == []
    assert body(lab.client.post(href, json={"text": "BRINE-410", "split": "final"}))["matches"] == []
    body(lab.client.post(href, json={"text": "é" * 65}), 422)


def write_splits(root, records):
    for split, family, name, text in records:
        path = root / split / family / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize("left,right", [
    ("# Source A\n\nNotice how the fins join at the end.\n", "# Source A\n\nNotice how the fins join at the end.\n"),
    ("# Source A\n\nNotice how the ﬁns join at the end.\n", "# Source B\n\nNOTICE HOW THE FINS JOIN AT THE END.\n"),
    ("# Source A\n\nOne two three four five six seven eight nine ten eleven twelve thirteen.\n",
     "# Source B\n\nOne two three four five six seven eight nine ten eleven twelve thirteen fourteen.\n"),
])
def test_cross_split_exact_and_approximate_duplicates(lab, tmp_path, left, right):
    root = tmp_path / "overlap"
    write_splits(root, [("train", "first", "a.md", left), ("final", "second", "b.md", right)])
    error = body(lab.client.post(f"{API}/preview", json={"kind": "local", "root": str(root)}), 400)["error"]
    assert error["code"] == "embedding_split_overlap"
    assert "first" in error["message"] and "second" in error["message"]


@pytest.mark.parametrize("negative_grade,negative_source,flagged,near_match", [
    (1, AUTHOR, False, False),
    (0, AUTHOR, True, False),
    (0, AUTHOR, False, True),
    (0, {"kind": "weak_heading", "label": "An unreviewed heading suggestion"}, False, False),
])
def test_disallowed_training_negative(lab, tmp_path, negative_grade, negative_source, flagged, near_match):
    root = tmp_path / "candidates"
    root.mkdir()
    first = "One two three four five six seven eight nine ten eleven twelve thirteen."
    other = (first + " Fourteen." if near_match else "The brass gauge chimes when its dial reaches the pressure mark.")
    (root / "a.md").write_text(first, encoding="utf-8")
    (root / "b.md").write_text(other, encoding="utf-8")
    (root / "sources.json").write_text(json.dumps({
        "version": 1,
        "sources": [{"path": "a.md", "family_id": "safeguards", "split": "train"},
                    {"path": "b.md", "family_id": "equipment", "split": "train"}],
        "near_matches": ([{"family_a": "equipment", "family_b": "safeguards", "reason": "Equivalent references"}]
                         if flagged else []),
    }), encoding="utf-8")
    _, built = prepare_local(lab.client, root)
    passages = body(lab.client.get(f"{API}/{built['bundle_id']}/passages"))["items"]
    good = next(p for p in passages if p["family_id"] == "safeguards")
    bad = next(p for p in passages if p["family_id"] == "equipment")
    query = label_record(built, passages, family_id="safeguards", text="How should I hear the chime?",
                         coverage="complete", answer_status="known_answer", use="train_example")
    labels = [labels_header(built), query, grade(query, good, 2), grade(query, bad, negative_grade, negative_source)]
    assert body(post_jsonl(lab.client, jsonl(labels)), 400)["error"]["code"] == "embedding_training_ineligible"


def test_manifest_flags_paraphrase_and_opens_nothing_unlisted(lab, tmp_path, monkeypatch):
    from modellab.embeddings import local

    root = tmp_path / "selected"
    root.mkdir()
    (root / "one.md").write_text("Plug the pump into a mains socket.", encoding="utf-8")
    (root / "two.md").write_text("Use wall power for the pump before beginning the run.", encoding="utf-8")
    (root / "unlisted.md").symlink_to(root / "missing")
    manifest = {
        "version": 1, "source_namespace": "village",
        "sources": [{"path": "one.md", "family_id": "first", "split": "train"},
                    {"path": "two.md", "family_id": "second", "split": "validation"}],
    }
    manifest_path = root / "sources.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def forbid_directory_scan(*_):
        pytest.fail("Manifest mode enumerated the folder.")

    monkeypatch.setattr(local, "_discover", forbid_directory_scan)
    _, approved = prepare_local(lab.client, root)
    assert approved["counts"]["sources"] == 2
    manifest["near_matches"] = [{"family_a": "first", "family_b": "second", "reason": "Equivalent pump instructions"}]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    response = lab.client.post(f"{API}/preview", json={"kind": "local", "root": str(root)})
    assert body(response, 400)["error"]["code"] == "embedding_split_overlap"


def test_bounded_links_stream_and_reset(lab, tmp_path):
    import os

    source = tmp_path / "origin"
    source.mkdir()
    note = source / "original.md"
    note.write_text("A note for the author.", encoding="utf-8")
    (source / "copy.md").symlink_to(note)
    selection = {"kind": "local", "root": str(source)}
    assert body(lab.client.post(f"{API}/preview", json=selection), 400)["error"]["code"] == "embedding_source_unavailable"
    (source / "copy.md").unlink()
    os.link(note, source / "other.txt")
    assert body(lab.client.post(f"{API}/preview", json=selection), 400)["error"]["code"] == "embedding_source_unavailable"
    (source / "other.txt").unlink()
    (source / "oversize.md").write_bytes(b"a" * (64 * 1024 + 1))
    body(lab.client.post(f"{API}/preview", json=selection), 413)
    (source / "oversize.md").unlink()
    raw = (b"x" * (1024 * 1024) for _ in range(9))
    response = lab.client.post(f"{API}/import-jsonl", content=raw, headers={"Content-Type": "application/x-ndjson"})
    assert body(response, 413)["error"]["code"] == "embedding_request_limit"
    assert not (lab.data_dir / "embedding_corpora").exists()

    _, saved = prepare_local(lab.client, source)
    outfile = lab.data_dir / "embedding_corpora" / "bundles" / f"{saved['bundle_id']}.jsonl"
    assert outfile.stat().st_mode & 0o777 == 0o600
    reset = body(lab.client.get("/api/settings/reset-preview"))
    assert "embedding_corpora" in {e["path"] for e in reset["entries"]}
    body(lab.client.post("/api/settings/reset", json={"token": reset["token"], "confirmation": reset["confirmation"]}))
    assert not outfile.exists()
    assert note.read_text(encoding="utf-8") == "A note for the author."


def test_corrupt_stored_bundle_and_linked_collection_are_refused(lab, tmp_path):
    base, _ = authored_rows(lab)
    location = lab.data_dir / "embedding_corpora"
    bundle = location / "bundles" / f"{base['bundle_id']}.jsonl"
    raw = bundle.read_bytes()
    bundle.write_bytes(raw.replace(b"before switching on.", b"before switching xx.", 1))
    assert body(lab.client.get(f"{API}/{base['bundle_id']}"), 400)["error"]["code"] == "invalid_embedding_identity"
    bundle.unlink()
    decoy = tmp_path / "decoy.jsonl"
    decoy.write_bytes(raw)
    bundle.symlink_to(decoy)
    assert body(lab.client.get(f"{API}/{base['bundle_id']}"), 409)["error"]["code"] == "embedding_storage_unavailable"
    location.rename(tmp_path / "stored")
    location.symlink_to(tmp_path / "stored", target_is_directory=True)
    assert body(lab.client.post(f"{API}/authored"), 409)["error"]["code"] == "embedding_storage_unavailable"
    assert decoy.read_bytes() == raw


@pytest.mark.parametrize(("question", "copied_text"), [
    ("One two three four five six seven eight nine ten eleven twelve thirteen.",
     "One two three four five six seven eight nine ten eleven twelve thirteen. Fourteen."),
    ("  Short   copied sentence. ", "ＳＨＯＲＴ COPIED SENTENCE."),
])
def test_cross_split_question_passage_overlap_is_refused(lab, tmp_path, question, copied_text):
    root = tmp_path / "question-overlap"
    write_splits(root, [
        ("train", "search", "a.md", "A distinct practice note about searching for wildlife."),
        ("validation", "counting", "b.md", copied_text),
    ])
    _, saved = prepare_local(lab.client, root)
    passages = body(lab.client.get(f"{API}/{saved['bundle_id']}/passages"))["items"]
    query = label_record(saved, passages, family_id="search", text=question)
    error = body(post_jsonl(lab.client, jsonl([labels_header(saved), query])), 400)["error"]
    assert error["code"] == "embedding_split_overlap"
    assert "counting" in error["message"] and "search" in error["message"]


def test_concurrent_publish_reuses_id_and_failed_write_leaves_no_bundle(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from modellab.downloads.safefs import Folder
    from modellab.embeddings import store
    from modellab.embeddings.authored import authored_bundle
    from modellab.errors import LabError

    raw = store.canonical_jsonl(authored_bundle())
    target = tmp_path / "concurrent"
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: store.import_jsonl(target, raw), range(4)))
    identifiers = {item.bundle_id for item in results}
    assert len(identifiers) == 1
    path = target / "embedding_corpora" / "bundles"
    assert [item.name for item in path.iterdir()] == [f"{next(iter(identifiers))}.jsonl"]

    def _fail_publish(*_):
        raise OSError("Simulated durability failure before rename")

    monkeypatch.setattr(Folder, "rename_exclusive", _fail_publish)
    failed = tmp_path / "failed"
    with pytest.raises(LabError, match="storage could not be opened safely"):
        store.import_jsonl(failed, raw)
    assert not any((failed / "embedding_corpora" / "bundles").iterdir())


def test_canonical_limit_applies_before_collection_is_created(tmp_path, monkeypatch):
    from modellab.embeddings import store
    from modellab.embeddings.authored import authored_bundle
    from modellab.errors import LabError

    monkeypatch.setattr(store, "MAX_JSONL_BYTES", 20_000)
    with pytest.raises(LabError) as failure:
        store.publish(tmp_path, authored_bundle())
    assert failure.value.code == "embedding_jsonl_limit"
    assert not (tmp_path / "embedding_corpora").exists()


def test_local_preview_obeys_allowed_folder_policy(tmp_path):
    from fastapi.testclient import TestClient

    from conftest import TEST_HOSTS
    from modellab.app import create_app

    allowed = tmp_path / "allowed"
    other = tmp_path / "not-shared"
    allowed.mkdir()
    other.mkdir()
    (allowed / "here.md").write_text("The allowed text.", encoding="utf-8")
    (other / "outside.md").write_text("A distinct disallowed text.", encoding="utf-8")
    (allowed / "hop").symlink_to(other, target_is_directory=True)
    app = create_app(tmp_path / "data", allowed_hosts=TEST_HOSTS, allowed_storage_folders=[allowed])
    with TestClient(app) as client:
        for outside in (other, allowed / "hop"):
            rejected = body(client.post(f"{API}/preview", json={"kind": "local", "root": str(outside)}), 403)
            assert rejected["error"]["code"] == "path_not_allowed"
        assert prepare_local(client, allowed)[1]["counts"]["passages"] == 1


def test_negative_cannot_come_from_family_flagged_with_any_known_positive(lab, tmp_path):
    root = tmp_path / "alt-positives"
    root.mkdir()
    facts = {
        "main": "To reverse the winch, pull the pin and rotate its crank left.",
        "alt": "Release the lock, then wind the handle anticlockwise.",
        "trap": "Pull the lock pin to turn the handle towards port.",
    }
    for family, text in facts.items():
        (root / f"{family}.md").write_text(text, encoding="utf-8")
    (root / "sources.json").write_text(json.dumps({
        "version": 1,
        "sources": [{"path": f"{family}.md", "family_id": family, "split": "train"} for family in facts],
        "near_matches": [{"family_a": "alt", "family_b": "trap", "reason": "Possibly equivalent winch details"}],
    }), encoding="utf-8")
    _, built = prepare_local(lab.client, root)
    passages = body(lab.client.get(f"{API}/{built['bundle_id']}/passages"))["items"]
    query = label_record(built, passages, family_id="main", text="How do I reverse the winch?",
                         coverage="complete", answer_status="known_answer", use="train_example")
    labels = [labels_header(built), query, *[
        grade(query, p, {"main": 3, "alt": 2, "trap": 0}[p["family_id"]]) for p in passages
    ]]
    assert body(post_jsonl(lab.client, jsonl(labels)), 400)["error"]["code"] == "embedding_training_ineligible"


def test_build_slot_covers_the_entire_request(lab, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from modellab.embeddings import local

    root = tmp_path / "source"
    root.mkdir()
    (root / "entry.md").write_text("This is the text for the delayed build.", encoding="utf-8")
    started, finish = Event(), Event()
    build = local.build_local

    def block(*args, **kwargs):
        started.set()
        assert finish.wait(5)
        return build(*args, **kwargs)

    monkeypatch.setattr(local, "build_local", block)
    reset = body(lab.client.get("/api/settings/reset-preview"))
    with ThreadPoolExecutor(max_workers=1) as pool:
        preview = pool.submit(lab.client.post, f"{API}/preview", json={"kind": "local", "root": str(root)})
        try:
            assert started.wait(5)
            assert body(lab.client.post(f"{API}/authored"), 409)["error"]["code"] == "embedding_corpus_busy"
            assert body(lab.client.post("/api/settings/reset", json={
                "token": reset["token"], "confirmation": reset["confirmation"],
            }), 409)["error"]["code"] == "reset_busy"
        finally:
            finish.set()
        assert body(preview.result())["counts"]["sources"] == 1
    assert body(lab.client.post(f"{API}/authored"))["counts"]["sources"] == 15


@pytest.mark.parametrize(("extension", "literal_keys"), [
    ("txt", {"PRINT-122", "PRINT-566", "PRINT-912"}),
    ("md", set()),
])
def test_text_and_markdown_keep_source_bytes_and_round_trip(lab, tmp_path, extension, literal_keys):
    from conftest import running_lab

    root = tmp_path / "source-format"
    root.mkdir()
    source_bytes = ("\ufeff> PRINT-122 vérifié\r\n# PRINT-566 Étape\r\n\r\n"
                    "<div>\r\nPRINT-912 journal 🖨\r\n</div>\r\n\r\n"
                    "État final PRINT-817 ready.\r\n").encode()
    (root / f"source.{extension}").write_bytes(source_bytes)
    _, built = prepare_local(lab.client, root)
    bundle_id = built["bundle_id"]
    href = f"{API}/{bundle_id}"
    listed = body(lab.client.get(f"{href}/passages"))["items"]
    assert {key for p in listed for key in p["exact_keys"]} == {"PRINT-817"} | literal_keys
    for code in ("PRINT-122", "PRINT-566", "PRINT-912", "PRINT-817"):
        matches = body(lab.client.post(f"{href}/exact-lookup", json={"text": code}))["matches"]
        assert bool(matches) == (code in literal_keys or code == "PRINT-817")
    for item in listed:
        passage = body(lab.client.get(f"{href}/passages/{item['id']}?confirm_private=true"))
        assert "\n\n".join(source_bytes[a:b].decode() for a, b in passage["ranges"]) == passage["text"]
        excerpt = passage["excerpt"]
        assert excerpt["text"].encode() == source_bytes[excerpt["byte_start"]:excerpt["byte_end"]]
        if extension == "txt":
            assert passage["heading_path"] == []
            assert "> PRINT-122 vérifié\r\n# PRINT-566 Étape" in passage["text"]
            assert "<div>\r\nPRINT-912 journal 🖨\r\n</div>" in passage["text"]
    original = export(lab.client, bundle_id, confirm_private=True).content
    assert next(r for r in rows(original) if r["type"] == "source")["text"].encode() == source_bytes
    with running_lab(tmp_path / "new-lab") as fresh:
        assert body(post_jsonl(fresh.client, original)) == built
        assert export(fresh.client, bundle_id, confirm_private=True).content == original


def test_catalogue_isolates_corrupt_entries_and_paginates_them(lab, tmp_path):
    authored, _ = authored_rows(lab)
    origin = tmp_path / "other-source"
    origin.mkdir()
    (origin / "available.md").write_text("Healthy separate corpus text.", encoding="utf-8")
    _, healthy = prepare_local(lab.client, origin)
    broken_id, healthy_id = authored["bundle_id"], healthy["bundle_id"]
    old = export(lab.client, broken_id).content
    damaged_path = lab.data_dir / "embedding_corpora" / "bundles" / f"{broken_id}.jsonl"
    damaged = b'{"type":"bundle","broken":true}\n'
    damaged_path.write_bytes(damaged)

    catalogue = body(lab.client.get(API))
    assert catalogue["items"] == [healthy]
    assert len(catalogue["unavailable"]) == 1
    problem = catalogue["unavailable"][0]
    assert problem["bundle_id"] == broken_id
    assert problem["error"]["code"] == "invalid_embedding_record"
    assert problem["error"]["message"] and problem["error"]["hint"]
    assert catalogue["next_after"] is None

    first_id = min(broken_id, healthy_id)
    first = body(lab.client.get(f"{API}?limit=1"))
    assert first["next_after"] == first_id
    second = body(lab.client.get(f"{API}?limit=1&after={first_id}"))
    assert second["next_after"] is None
    assert first["items"] + second["items"] == [healthy]
    assert first["unavailable"] + second["unavailable"] == [problem]

    assert body(lab.client.get(f"{API}/{broken_id}"), 400)["error"]["code"] == "invalid_embedding_record"
    assert body(lab.client.get(f"{API}/{healthy_id}"))["bundle_id"] == healthy_id
    assert body(post_jsonl(lab.client, old), 409)["error"]["code"] == "embedding_bundle_collision"
    assert damaged_path.read_bytes() == damaged
