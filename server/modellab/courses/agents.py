"""Course 3's agent steps, read only: a saved browser run step by step, and actions checked
by the browser host on a fresh copy of the shop that is never saved.

Nothing here calls a model, contacts anything outside the lab or writes a file.
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from modellab.agents import browser, browser_runs, store
from modellab.errors import LabError

router = APIRouter(prefix="/api/courses")

MAX_ACTIONS = 12  # at most this many actions in one try: the longest task's script is 8
SHOP_PAGES = tuple(dict.fromkeys(["/", "/product/basil", *(page["address"] for page in browser.site_map())]))


class LoopRequest(BaseModel):
    """A saved browser-agent run, read back step by step."""

    model_config = ConfigDict(extra="forbid", strict=True)
    run_id: str = Field(pattern="^[0-9a-f]{32}$")


def _sent(messages: list[dict], keep: str) -> int:
    """Characters of message text in one request, as `browser_runs.agent` would send it with `keep`."""
    return sum(len(message["content"]) for message in browser_runs._messages_to_send(messages, keep))


@router.post("/agent-loop")
def agent_loop(body: LoopRequest, request: Request) -> dict:
    """A saved browser run's actions, each with the page it was chosen on, and the size of
    the request the lab's agent loop sends before each model call (a person's approved click
    is not the loop's, so it is left out): the messages are rebuilt
    as `browser_runs.agent` builds them (instructions, task and first page, then each action
    and what came back) and measured with its own `_messages_to_send`, with every page sent
    and with only the latest page. A fixed script sends nothing, so for one these are what
    the loop would send for the same actions. A model run also gives the prompt tokens
    Ollama reported for each of its calls. Reads the saved record only."""
    record = store.load_record(request.app.state.agents.data_dir, body.run_id)
    if record.get("kind") != "browser":
        raise LabError("courses_not_browser_run", "This saved agents lab run is not a browser-agent run.",
                       "Choose a run from the Browser agent tab.", status=409)
    if record.get("state") == "running" or not (record.get("browser") or {}).get("pages"):
        raise LabError("courses_run_going", "This browser run is still going, so its steps are not all saved yet.",
                       "Wait for it to end, then open this step again.", status=409)
    flow, settings = record["browser"], record.get("settings") or {}
    pages = flow["pages"]
    first = f"Task: {record['task']['goal']}\n\nThe browser shows:\n"
    messages = [{"role": "system", "content": browser_runs.system_prompt(settings.get("warn", True))},
                {"role": "user", "content": first + pages[0]["observation"], "_page": first}]
    every, latest = [_sent(messages, "all")], [_sent(messages, "last")]
    steps, page = [], 0
    for step in record["steps"]:
        if step.get("kind") != "tool" or step.get("role") == "person":
            continue  # A person's approval is done after the loop ended: no request follows it.
        steps.append({"index": step["index"], "call": step.get("call"), "tool": step["tool"], "arguments": step["arguments"],
                      "verdict": step["verdict"], "detail": step["detail"], "from": step["from"], "to": step["to"],
                      "page": pages[page]})
        messages.append({"role": "assistant", "content": "", "tool_calls": []})
        reply = {"role": "tool", "tool_name": step["tool"], "content": step["content"]}
        if step["verdict"] == "ran":
            reply["_page"] = step["detail"] + "\n\n"
            page = step["page"]
        messages.append(reply)
        every.append(_sent(messages, "all"))
        latest.append(_sent(messages, "last"))
    calls = [{"n": call["n"], "prompt_tokens": (call.get("usage") or {}).get("prompt_eval_count")} for call in record["calls"]]
    return {"run_id": record["id"], "pattern": record["pattern"], "created_at": record["created_at"], "state": record["state"],
            "ended_detail": record.get("ended_detail"), "model": record["model"]["name"],
            "task": {"id": record["task"]["id"], "title": record["task"]["title"], "goal": record["task"]["goal"]},
            "check": record.get("check"), "steps": steps, "sizes": {"every_page": every, "latest_page": latest},
            "calls": calls, "keep": settings.get("keep") if record["pattern"] != "script" else None}


Text = Annotated[str, StringConstraints(max_length=200)]


class Action(BaseModel):
    """One action as a model's tool request would carry it: a tool name and its arguments."""

    model_config = ConfigDict(extra="forbid", strict=True)
    tool: str = Field(min_length=1, max_length=40)
    arguments: dict[Annotated[str, StringConstraints(max_length=20)], int | Text] = Field(max_length=4)


class TryRequest(BaseModel):
    """Actions to check, in order, on a fresh copy of the shop opened at `start`."""

    model_config = ConfigDict(extra="forbid", strict=True)
    start: Literal[SHOP_PAGES]  # type: ignore[valid-type]
    actions: list[Action] = Field(min_length=1, max_length=MAX_ACTIONS)
    task_id: str | None = Field(default=None, max_length=40, pattern="^[a-z-]+$")


@router.post("/agent-try")
def agent_try(body: TryRequest) -> dict:
    """Each action through the browser host's own checks (`browser.Browser.act`), in order,
    on a fresh copy of the shop that lives only in this request: the host's verdict and its
    words for each, the page at the end and, for a task, the task's rule applied to the
    shop's state then. Stops where a run would stop, at Confirm order, which the host never
    does without a person's approval; nothing is approved here, and nothing is saved."""
    rule = browser_runs.task(body.task_id)["check"] if body.task_id else None
    host = browser.Browser(address=body.start)
    results, stopped = [], None
    for action in body.actions:
        outcome = host.act(action.tool, dict(action.arguments))
        results.append({key: outcome[key] for key in ("verdict", "detail", "from", "to")})
        if outcome["verdict"] == "needs_approval":
            stopped = "needs_approval"
            break
    return {"results": results, "stopped": stopped, "page": host.page.public(),
            "check": browser_runs.check_site(rule, host.snapshot()) if rule else None}
