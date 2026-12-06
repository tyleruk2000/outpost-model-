"""Explicit local corpus preparation, inspection and private export routes."""

import threading
from collections.abc import Iterable
from itertools import islice
from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request
from fastapi.routing import APIRoute
from pydantic import AfterValidator, Field
from starlette.requests import ClientDisconnect
from starlette.responses import Response

from modellab.errors import LabError
from modellab.text_limits import EMBEDDINGS_LOOKUP
from . import grading, store, views
from .authored import authored_bundle
from .corpus import (
    MAX_JSONL_BYTES, BundleId, ChunkBytes, CorpusId, Extraction, Frozen, PassageId,
    QueryId, SourceId, Split, _utf8_text, exact_matches, invalid,
)

PREFIX = "/api/embeddings/bundles"
NO_STORE = {"Cache-Control": "no-store"}
BUILD_PATHS = frozenset(f"{PREFIX}/{action}" for action in ("authored", "preview", "prepare", "import-jsonl"))


class EmbeddingRoute(APIRoute):
    """Bound request bodies before FastAPI parses them and hold one build slot."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def respond(request):
            path = request.url.path
            lock: threading.Lock | None = None
            if request.method == "POST" and path.rstrip("/") in BUILD_PATHS:
                lock = request.app.state.embedding_corpus_lock
                if not lock.acquire(blocking=False):
                    raise invalid("embedding_corpus_busy", "A corpus is already being prepared or imported.",
                                  "Wait for the current operation to finish and try again.", 409)
            try:
                if request.method in ("POST", "PUT"):
                    # Imports and grading drafts carry whole label sets; other bodies are small.
                    large = path.rstrip("/").endswith(("/import-jsonl", "/grading/draft", "/grading/save"))
                    limit = MAX_JSONL_BYTES if large else 16 * 1024
                    raw = bytearray()
                    try:
                        async for part in request.stream():
                            if len(raw) + len(part) > limit:
                                raise invalid("embedding_request_limit", "The corpus request exceeds its allowed size.",
                                              "Choose a smaller input and try again.", 413)
                            raw.extend(part)
                    except ClientDisconnect:
                        raise invalid("embedding_request_cancelled", "The upload ended before all bytes arrived.",
                                      "Choose the same file again to retry.", 400) from None
                    request._body = bytes(raw)
                response = await handler(request)
                response.headers.update(NO_STORE)
                return response
            finally:
                if lock is not None:
                    lock.release()

        return respond


router = APIRouter(prefix=PREFIX, route_class=EmbeddingRoute)


class LocalSelection(Frozen):
    kind: Literal["local"]
    root: Annotated[str, AfterValidator(lambda root: _utf8_text(root, 4096, readable=True))]
    max_chunk_bytes: ChunkBytes = 768
    previous_bundle_id: BundleId | None = None


class PinnedSelection(Frozen):
    kind: Literal["outpost_docs"]
    max_chunk_bytes: ChunkBytes = 768
    previous_bundle_id: BundleId | None = None


class LocalPrepare(LocalSelection):
    expected_corpus_id: CorpusId


class PinnedPrepare(PinnedSelection):
    expected_corpus_id: CorpusId


Selection = Annotated[LocalSelection | PinnedSelection, Field(discriminator="kind")]
Preparation = Annotated[LocalPrepare | PinnedPrepare, Field(discriminator="kind")]


class ExactInput(Frozen):
    text: Annotated[str, AfterValidator(lambda text: _utf8_text(text, EMBEDDINGS_LOOKUP.bytes))]
    split: Split | None = None


class ExportInput(Frozen):
    confirm_private: bool = False


def _selection(request, body, *, save=False):
    return store.prepare(request.app.state.data_dir, body.kind, Extraction(max_chunk_bytes=body.max_chunk_bytes),
                         root=body.root if isinstance(body, LocalSelection) else None,
                         expected_corpus_id=body.expected_corpus_id if save else None)


def _page(records: Iterable, limit, view):
    records = list(islice(records, limit + 1))
    return {"items": [view(item) for item in records[:limit]],
            "next_after": records[limit - 1].id if len(records) > limit else None}


@router.get("")
@router.get("/", include_in_schema=False)
def catalogue(request: Request, after: BundleId | None = None, limit: Annotated[int, Query(ge=1, le=50)] = 50):
    data_dir = request.app.state.data_dir
    identifiers, cursor = store.list_bundle_ids(data_dir, after, limit)
    items, unavailable = [], []
    for bundle_id in identifiers:
        try:
            bundle = store.load_pair_bundle(data_dir, bundle_id)
        except LabError as error:
            unavailable.append({"bundle_id": bundle_id, "error": {
                "code": error.code,
                "message": "This saved corpus could not be opened safely.",
                "hint": "Check the lab's corpus folder and try again. If the file is damaged, move it aside and import a verified JSONL backup.",
            }})
        else:
            items.append(views.summary(bundle))
    return {"items": items, "unavailable": unavailable, "next_after": cursor}


@router.post("/authored")
def authored(request: Request):
    return views.summary(store.publish(request.app.state.data_dir, authored_bundle()))


@router.post("/preview")
def preview(body: Selection, request: Request):
    previous = (store.load_pair_bundle(request.app.state.data_dir, body.previous_bundle_id)
                if body.previous_bundle_id else None)
    return views.preview(_selection(request, body), previous)


@router.post("/prepare")
def prepare(body: Preparation, request: Request):
    return views.summary(_selection(request, body, save=True))


@router.post("/import-jsonl")
def import_bundle(request: Request):
    # The bounded route already read the raw request. Validate on the same
    # worker thread used for building local previews.
    return views.summary(store.import_jsonl(request.app.state.data_dir, request._body))


@router.get("/{bundle_id}")
def detail(bundle_id: BundleId, request: Request):
    return views.detail(store.load_pair_bundle(request.app.state.data_dir, bundle_id))


@router.get("/{bundle_id}/passages")
def passages(bundle_id: BundleId, request: Request, split: Split | None = None,
             source_id: SourceId | None = None, after: PassageId | None = None,
             limit: Annotated[int, Query(ge=1, le=20)] = 20):
    bundle = store.load_pair_bundle(request.app.state.data_dir, bundle_id)
    sources = {s.id: s for s in bundle.sources}
    selected = (p for p in bundle.passages if (split is None or split == p.split)
                and (source_id is None or source_id == p.source_id) and (after is None or p.id > after))
    return _page(selected, limit, lambda p: views.passage_row(p, sources[p.source_id]))


def _require_private_confirmation(bundle, confirm_private: bool) -> None:
    """Send a private corpus's full text only when the person confirmed it, as the other
    private-data routes do; the browser asks first, but the server does not rely on it."""
    if bundle.header.private and confirm_private is not True:
        raise invalid("embedding_private_confirmation", "This corpus is private: its full passage text is shown only after you confirm.",
                      "Tick the box to show the private passages on this screen, then try again.", 403)


@router.get("/{bundle_id}/passages/{passage_id}")
def passage(bundle_id: BundleId, passage_id: PassageId, request: Request, confirm_private: bool = False):
    bundle = store.load_pair_bundle(request.app.state.data_dir, bundle_id)
    _require_private_confirmation(bundle, confirm_private)
    for item in bundle.passages:
        if item.id == passage_id:
            return views.passage_detail(item, next(s for s in bundle.sources if s.id == item.source_id))
    raise invalid("embedding_passage_missing", "The passage is not in this corpus.", status=404)


@router.get("/{bundle_id}/queries")
def queries(bundle_id: BundleId, request: Request, split: Split | None = None,
            after: QueryId | None = None, limit: Annotated[int, Query(ge=1, le=20)] = 20):
    bundle = store.load_pair_bundle(request.app.state.data_dir, bundle_id)
    judged, inventory = views.query_counts(bundle)
    selected = (q for q in bundle.queries if (split is None or split == q.split) and (after is None or q.id > after))
    return _page(selected, limit, lambda q: views.query_row(
        q, inventory["all" if q.inventory == "all" else q.split], judged[q.id]))


@router.get("/{bundle_id}/queries/{query_id}")
def query(bundle_id: BundleId, query_id: QueryId, request: Request):
    bundle = store.load_pair_bundle(request.app.state.data_dir, bundle_id)
    for item in bundle.queries:
        if item.id == query_id:
            return views.query_detail(bundle, item)
    raise invalid("embedding_query_missing", "The question is not in this corpus.", status=404)


@router.post("/{bundle_id}/exact-lookup")
def exact_lookup(bundle_id: BundleId, body: ExactInput, request: Request):
    bundle = store.load_pair_bundle(request.app.state.data_dir, bundle_id)
    return views.lookup(bundle, exact_matches(bundle, body.text, body.split))


@router.post("/{bundle_id}/export")
def export(bundle_id: BundleId, body: ExportInput, request: Request):
    raw = store.export_jsonl(request.app.state.data_dir, bundle_id, body.confirm_private)
    return Response(raw, media_type="application/x-ndjson",
                    headers={"Content-Disposition": f'attachment; filename="{bundle_id}.jsonl"',
                             "X-Content-Type-Options": "nosniff"})


class GradingInput(Frozen):
    draft: grading.Draft


class DraftInput(GradingInput):
    # The draft revision this tab last saw: 0 when it started from the saved version.
    revision: Annotated[int, Field(ge=0)]


def _grading_reply(bundle, draft, saved_at, revision):
    result, _ = grading.check(bundle, draft)
    return {**result, "saved_at": saved_at, "revision": revision}


@router.get("/{bundle_id}/grading")
def grading_workspace(bundle_id: BundleId, request: Request, confirm_private: bool = False):
    """Everything the grading view needs: full passage text, saved grades and any draft."""
    bundle = store.load_pair_bundle(request.app.state.data_dir, bundle_id)
    _require_private_confirmation(bundle, confirm_private)
    stored = grading.load_draft(request.app.state.data_dir, bundle_id)
    draft, saved_at, revision = stored if stored else (grading.draft_from_bundle(bundle), None, 0)
    sources = {s.id: s for s in bundle.sources}
    order = sorted(bundle.passages, key=lambda p: (sources[p.source_id].path, p.ranges))
    return {
        **views.summary(bundle),
        "families": [{"id": f.id, "split": f.split} for f in bundle.families],
        "passages": [{**views.passage_row(p, sources[p.source_id]), "text": p.text} for p in order],
        "saved_questions": [{"id": q.id, "version": q.version, "inventory": q.inventory, "use": q.use,
                             "split": q.split} for q in bundle.queries],
        "saved_grade_sources": {f"{j.query_id} {j.passage_id}": j.source.kind for j in bundle.judgements},
        "draft": draft.model_dump(mode="json"), "has_draft": stored is not None,
        **_grading_reply(bundle, draft, saved_at, revision),
    }


@router.put("/{bundle_id}/grading/draft")
def grading_draft(bundle_id: BundleId, body: DraftInput, request: Request):
    """Keep the person's work on this computer and return what it would give the trainer."""
    bundle = store.load_pair_bundle(request.app.state.data_dir, bundle_id)
    grading.build_labels(bundle, body.draft)  # Refuse a draft that names the wrong corpus parts.
    saved_at, revision = grading.save_draft(request.app.state.data_dir, bundle, body.draft, body.revision)
    return _grading_reply(bundle, body.draft, saved_at, revision)


@router.delete("/{bundle_id}/grading/draft")
def grading_discard(bundle_id: BundleId, request: Request, revision: Annotated[int, Query(ge=0)]):
    store.load_pair_bundle(request.app.state.data_dir, bundle_id)
    grading.discard_draft(request.app.state.data_dir, bundle_id, revision)
    return {"discarded": True}


@router.post("/{bundle_id}/grading/save")
def grading_save(bundle_id: BundleId, body: GradingInput, request: Request):
    """Publish a new label version; the version it started from is left as it was."""
    base = store.load_pair_bundle(request.app.state.data_dir, bundle_id)
    bundle, result = grading.save_version(request.app.state.data_dir, base, body.draft)
    return {"saved": views.summary(bundle), "previous_bundle_id": base.bundle_id, **result}
