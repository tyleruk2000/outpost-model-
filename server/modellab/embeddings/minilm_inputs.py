"""Project verified corpus evidence for the isolated MiniLM interpreter."""

from collections import defaultdict

from modellab.embeddings import evaluation, store
from modellab.embeddings.corpus import SPLITS, PairBundle, canonical, digest, eligible_candidates, invalid, row, sha
from modellab.training.embedding_input import split_evidence

MAX_SELECTION_BYTES = 16 * 1024**2


def project_minilm_input(bundle: PairBundle) -> tuple[bytes, bytes]:
    """Return the exact corpus JSONL and canonical selection for a verified bundle."""
    bundle_jsonl = store.canonical_jsonl(bundle)
    training_queries = []
    evaluation_queries = []
    training_ids: set[str] = set()
    evaluation_ids: set[str] = set()
    texts = {passage.id: passage.text for passage in bundle.passages}
    grades: dict[str, dict[str, int]] = defaultdict(dict)
    for judgement in bundle.judgements:
        grades[judgement.query_id][judgement.passage_id] = judgement.grade

    for query in sorted(bundle.queries, key=lambda item: item.id):
        if query.split not in evaluation.MEASURED_SPLITS:
            continue
        record = {"id": query.id, "version": query.version, "text": query.text}
        inventory = evaluation.query_inventory(bundle, query)
        query_grades = grades[query.id]
        evaluation_queries.append({
            **record, "split": query.split, "inventory_ids": inventory,
            "grades": {pid: query_grades[pid] for pid in inventory if pid in query_grades},
            "answer_status": query.answer_status,
        })
        evaluation_ids.update(inventory)

        if query.split == "train" and query.use == "train_example":
            candidates = eligible_candidates(bundle, query.id)
            if candidates.positive_ids and candidates.negative_ids:
                training_queries.append({
                    **record, "positive_ids": candidates.positive_ids, "negative_ids": candidates.negative_ids,
                })
                training_ids.update(candidates.positive_ids)
                training_ids.update(candidates.negative_ids)

    def passages(ids):
        return [{"id": pid, "text": texts[pid]} for pid in sorted(ids)]

    header = bundle.header
    selection = canonical({
        "format": "modellab-minilm-input", "version": 1, "bundle_id": bundle.bundle_id,
        "corpus_id": bundle.corpus_id, "bundle_sha256": sha(bundle_jsonl), "private": header.private,
        "source_kind": header.source_kind, "source_revision": header.source_revision,
        "judgements_sha256": digest("embedding_judgements", judgements=[row(j) for j in bundle.judgements]),
        "splits": {split: split_evidence(bundle, split) for split in SPLITS},
        "training": {"queries": training_queries, "passages": passages(training_ids)},
        "evaluation": {"queries": evaluation_queries, "passages": passages(evaluation_ids)},
    })
    if len(selection) > MAX_SELECTION_BYTES:
        raise invalid("embedding_minilm_selection_limit", "A MiniLM input selection must be at most 16 MiB.",
                      "Choose a corpus with fewer passages or grades.", 413)
    return bundle_jsonl, selection
