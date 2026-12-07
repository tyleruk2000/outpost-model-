"""Checks for "From model to assistant": a knowledge-base snapshot, a word search of it,
and a browser-agent run whose outcome the shop's own state passed."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from modellab.errors import LabError

from .checks import fresh_says, made_since, register

# How many saved items a check reads at most, so a check stays quick on a full lab.
MAX_READ = 500
METHODS = {"bm25": "word search (BM25)", "scratch_encoder": "saved scratch encoder", "minilm": "MiniLM"}


def _all(store, collection: str):
    """Every saved summary of a knowledge collection, page by page, up to `MAX_READ`."""
    after, seen = None, 0
    while seen < MAX_READ:
        page = store.catalogue(collection, after, 50)
        for item in page["items"]:
            seen += 1
            if not item.get("unavailable"):
                yield item
        after = page["next"]
        if after is None:
            return


def same_question(a: str, b: str) -> bool:
    """Questions compared as a learner types them: case, spaces and a final question mark ignored."""
    tidy = lambda text: re.sub(r"\s+", " ", text).strip().rstrip("?").strip().casefold()  # noqa: E731
    return tidy(a) == tidy(b)


@register("knowledge_snapshot_ready")
def knowledge_snapshot_ready(state, params) -> dict:
    """Any saved knowledge-base snapshot: a dataset cut into passages."""
    found = next(_all(state.knowledge.store, "snapshots"), None)
    if found is None:
        return {"passed": False, "says": "The knowledge-base lab holds no saved snapshot yet."}
    return {"passed": True, "says": f"Found a snapshot of {found['chunk_count']:,} passages.",
            "found": {"kind": "snapshot", "id": found["id"], "chunks": found["chunk_count"]}}


class SearchParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["bm25", "scratch_encoder", "minilm"] | None = None
    question: str | None = Field(default=None, min_length=1, max_length=200)


@register("knowledge_search_done", SearchParams)
def knowledge_search_done(state, params: SearchParams) -> dict:
    """A saved search of the asked method, for the asked question if one is named."""
    store = state.knowledge.store
    method = [item for item in _all(store, "searches") if params.kind is None or item.get("retrieval_kind") == params.kind]
    asked = METHODS[params.kind] if params.kind else "search"
    if not method:
        return {"passed": False, "says": f"No saved {asked} yet."}
    if params.question is None:
        return {"passed": True, "says": f"Found a saved {asked} with {method[0]['selected_count']} passages kept.",
                "found": {"kind": "search", "id": method[0]["id"]}}
    for item in method:
        try:
            question = store.load("searches", item["id"]).question
        except (LabError, AttributeError):
            continue
        if same_question(question, params.question):
            return {"passed": True, "says": f"Found your {asked} for “{question}”.", "found": {"kind": "search", "id": item["id"]}}
    many = f"{len(method):,} saved searches" + (f" by {asked}" if params.kind else "")
    count = f"one saved {asked}" if len(method) == 1 else many
    return {"passed": False, "says": f"No saved {asked} for “{params.question}” yet; you have {count}, for other questions."}


class BrowserParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str | None = Field(default=None, pattern="^[a-z-]+$", max_length=40)


@register("agent_browser_passed", BrowserParams, fresh=True)
def agent_browser_passed(state, params: BrowserParams, since=None) -> dict:
    """A finished browser-agent run (fixed script or model) that the check on the shop's
    state passed; with `since`, one started since then."""
    runs, _ = state.agents.runs(MAX_READ)
    every = [run for run in runs if run.get("kind") == "browser" and (params.task_id is None or run.get("task_id") == params.task_id)]
    browser = [run for run in every if made_since(run.get("created_at"), since)]
    if since is not None and every and not browser:
        return {"passed": False, "says": f"Your runs of this browser task were all made before this lesson. {fresh_says(since)}"}
    passed = [run for run in browser if run.get("passed") is True]
    if passed:
        run = passed[0]
        how = "the fixed script" if run.get("pattern") == "script" else f"the model {run.get('model')}"
        return {"passed": True, "says": f"Found a run by {how} that the shop's own state passed.",
                "found": {"kind": "agents-run", "id": run["id"], "pattern": run.get("pattern")}}
    what = "of this browser task" if params.task_id else "by the browser agent"
    if browser:
        runs = "one run" if len(browser) == 1 else f"{len(browser):,} runs"
        return {"passed": False, "says": f"You have {runs} {what}, but the shop's state passed none of them."}
    return {"passed": False, "says": f"The agents lab holds no run {what} yet."}


@register("encoder_ready")
def encoder_ready(state, params) -> dict:
    """The newest finished encoder trained from scratch (Train, Embedding model from scratch)
    with a saved step: the one course 3's search by meaning reads, at its last saved step."""
    runs = [run for run in state.worker.store.list(read_only=True)  # newest first
            if run.kind == "embedding" and run.status == "finished" and run.steps_available]
    if not runs:
        return {"passed": False, "says": "The lab holds no finished encoder trained from scratch yet."}
    run, last = runs[0], max(runs[0].steps_available)
    updates = f"{run.step:,} update" + ("" if run.step == 1 else "s")
    return {"passed": True, "says": f"Found a scratch encoder trained {updates}, saved at update {last:,}.",
            "found": {"kind": "run", "id": run.id, "step": last}}
