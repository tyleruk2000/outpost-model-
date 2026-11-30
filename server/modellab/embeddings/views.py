"""Bounded public views of the same verified bundle used by the terminal."""

from collections import Counter

from .corpus import SPLITS, eligible_candidates, inventory_passage_ids, row


def _counts(families, sources, passages, queries, judgements):
    return {"families": len(families), "sources": len(sources), "passages": len(passages),
            "queries": len(queries), "judgements": len(judgements),
            "eligible_training_queries": sum(q.use == "train_example" for q in queries)}


def summary(bundle):
    """Return the public catalogue labels and measured counts."""
    return {"bundle_id": bundle.bundle_id, "corpus_id": bundle.corpus_id,
            "label": bundle.header.label, "private": bundle.header.private,
            "source_kind": bundle.header.source_kind,
            "counts": _counts(bundle.families, bundle.sources, bundle.passages,
                              bundle.queries, bundle.judgements)}


def detail(bundle):
    """Add extraction, coverage, origin and the exact family assignments."""
    header = bundle.header
    families = {f.id: f.split for f in bundle.families}
    query_splits = {q.id: q.split for q in bundle.queries}
    source_passages = Counter(p.source_id for p in bundle.passages)
    return {
        **summary(bundle),
        "origin": {"namespace": header.source_namespace, "revision": header.source_revision,
                   "licence_notice": header.licence_notice},
        "extraction": header.extraction.model_dump(),
        "selection_policy": header.selection_policy.model_dump(mode="json"),
        "splits": {split: _counts(
            [f for f in bundle.families if f.split == split],
            [s for s in bundle.sources if families[s.family_id] == split],
            [p for p in bundle.passages if p.split == split],
            [q for q in bundle.queries if q.split == split],
            [j for j in bundle.judgements if query_splits[j.query_id] == split],
        ) for split in SPLITS},
        "families": [{"id": f.id, "split": f.split} for f in bundle.families],
        "sources": [{
            "id": s.id, "family_id": s.family_id, "split": families[s.family_id], "path": s.path,
            "revision": s.revision, "licence": s.licence, "byte_sha256": s.byte_sha256,
            "bytes": len(s.text.encode("utf-8")), "passages": source_passages[s.id],
            "git_blob_oid": s.git_blob_oid,
        } for s in sorted(bundle.sources, key=lambda source: source.path)],
        "coverage": Counter({c: sum(q.coverage == c for q in bundle.queries)
                             for c in ("complete", "partial", "unknown")}),
        "answer_statuses": Counter({a: sum(q.answer_status == a for q in bundle.queries)
                                    for a in ("known_answer", "declared_no_answer", "undetermined")}),
        "judgement_provenance": dict(sorted(Counter(j.source.kind for j in bundle.judgements).items())),
        "near_matches": [row(note) for note in bundle.near_matches],
        "overlap_check": ("The lab checks exact copies and overlapping word trigrams. "
                          "Paraphrases can escape this check. Group known equivalents in one family."),
    }


def passage_row(passage, source, *, full_preview=False):
    """Return a short inspection row sortable by its stable passage ID."""
    text = passage.text
    preview = text if full_preview or len(text) <= 200 else text[:199] + "…"
    return {"id": passage.id, "source_id": source.id, "source_path": source.path,
            "family_id": passage.family_id, "split": passage.split,
            "heading_path": passage.heading_path, "preview": preview,
            "exact_keys": passage.exact_keys}


def passage_detail(passage, source):
    """Expose the copied text and its bounded original UTF-8 byte interval."""
    raw = source.text.encode("utf-8")
    start, end = passage.ranges[0][0], passage.ranges[-1][1]
    return {**passage_row(passage, source), "text": passage.text, "text_sha256": passage.text_sha256,
            "ranges": passage.ranges,
            "excerpt": {"byte_start": start, "byte_end": end, "text": raw[start:end].decode("utf-8")},
            "source_revision": source.revision, "source_licence": source.licence,
            "source_byte_sha256": source.byte_sha256, "extraction_version": 1}


def preview(bundle, previous=None):
    """Show a prospective corpus and changes without attaching previous labels."""
    sources = {s.id: s for s in bundle.sources}
    result = detail(bundle)
    result.pop("bundle_id")
    result["samples"] = [passage_detail(p, sources[p.source_id]) for p in bundle.passages[:3]]
    comparison = None
    if previous is not None:
        before, current = {p.id for p in previous.passages}, {p.id for p in bundle.passages}
        lost = before - current
        comparison = {"previous_bundle_id": previous.bundle_id, "retained_passages": len(before & current),
                      "new_passages": len(current - before), "removed_passages": len(lost),
                      "invalidated_judgements": sum(j.passage_id in lost for j in previous.judgements)}
    result["comparison"] = comparison
    return result


def query_row(query, passage_count, judged):
    """Show the recorded question and actual grading coverage."""
    item = row(query)
    del item["type"]
    del item["answer_source"]
    return {**item, "inventory_count": passage_count, "judged_count": judged}


def query_counts(bundle):
    judged = Counter(j.query_id for j in bundle.judgements)
    inventories = Counter(p.split for p in bundle.passages)
    inventories["all"] = len(bundle.passages)
    return judged, inventories


def query_detail(bundle, query):
    """Return sparse grades, answer evidence and the permitted training candidates."""
    judgements = [j for j in bundle.judgements if j.query_id == query.id]
    inventory = inventory_passage_ids(bundle.passages, query.inventory, query.split)
    known_judgements = [row(j) for j in judgements]
    options = eligible_candidates(bundle, query.id)
    sources = {s.id: s for s in bundle.sources}
    visible = set(inventory)
    return {**query_row(query, len(inventory), len(judgements)),
            "answer_source": query.answer_source.model_dump() if query.answer_source else None,
            "judgements": known_judgements, "inventory_passage_ids": inventory,
            "inventory_passages": [passage_row(p, sources[p.source_id]) for p in bundle.passages
                                   if p.id in visible],
            "eligible_positive_ids": options.positive_ids, "eligible_negative_ids": options.negative_ids}


def lookup(bundle, matches):
    sources = {s.id: s for s in bundle.sources}
    return {"bundle_id": bundle.bundle_id, "mode": "exact_id",
            "matches": [passage_row(p, sources[p.source_id], full_preview=True) for p in matches]}
