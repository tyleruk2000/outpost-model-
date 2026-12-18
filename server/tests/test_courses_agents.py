"""Course 3's agent steps: a saved browser run read back step by step with the size of what
the agent loop sends after each step, both ways the lab can send pages; and actions checked
by the browser host on a fresh, unsaved copy of the shop. Both read only; nothing is saved."""

import json

from modellab.agents import browser, browser_runs

SCRIPT_RUN = {"kind": "browser", "pattern": "script", "repeats": 1, "num_ctx": 8192, "budget": 12, "overflow": "refuse"}


def files(lab):
    return sorted((path.relative_to(lab.data_dir), path.stat().st_mtime_ns) for path in lab.data_dir.rglob("*") if path.is_file())


def script_run(lab, task_id: str) -> str:
    from test_runs_api import wait_for

    started = lab.client.post("/api/agents/runs", json={**SCRIPT_RUN, "task_id": task_id})
    assert started.status_code == 202, started.text
    wait_for(lambda: (lab.client.get("/api/agents/active").json()["active"] or {}).get("state") in ("complete", "waiting"), timeout=30)
    # The batch names its runs as it makes them; read the saved one back.
    return next(run["id"] for run in lab.client.get("/api/agents").json()["runs"] if run["task_id"] == task_id)


def sent_text(messages: list[dict]) -> int:
    return sum(len(message["content"]) for message in messages)


def test_agent_loop_reads_a_script_run_step_by_step_with_what_each_request_would_carry(lab):
    run_id = script_run(lab, "basket-tomato")
    record = lab.client.get(f"/api/agents/runs/{run_id}").json()
    before = files(lab)
    made = lab.client.post("/api/courses/agent-loop", json={"run_id": run_id})
    assert made.status_code == 200, made.text
    data = made.json()
    assert files(lab) == before
    assert (data["run_id"], data["pattern"], data["task"]["id"]) == (run_id, "script", "basket-tomato")
    actions = [step for step in record["steps"] if step["kind"] == "tool"]
    assert [(s["tool"], s["arguments"], s["verdict"], s["detail"]) for s in data["steps"]] == [
        (s["tool"], s["arguments"], s["verdict"], s["detail"]) for s in actions]
    # The page each action was chosen on: the first page, then the page the action before it left.
    pages = record["browser"]["pages"]
    assert data["steps"][0]["page"]["observation"] == pages[0]["observation"]
    assert data["steps"][1]["page"]["address"] == "/seeds"
    assert [e["number"] for e in data["steps"][1]["page"]["elements"] if e.get("number")] == list(range(1, 10))

    # What the agent loop sends, rebuilt as `browser_runs.agent` builds it and measured with its own `_messages_to_send`.
    first = f"Task: {record['task']['goal']}\n\nThe browser shows:\n"
    messages = [{"role": "system", "content": browser_runs.system_prompt(True)},
                {"role": "user", "content": first + pages[0]["observation"], "_page": first}]
    every, latest = [sent_text(browser_runs._messages_to_send(messages, "all"))], [sent_text(browser_runs._messages_to_send(messages, "last"))]
    for step in actions:
        messages.append({"role": "assistant", "content": "", "tool_calls": []})
        reply = {"role": "tool", "tool_name": step["tool"], "content": step["content"]}
        if step["verdict"] == "ran":
            reply["_page"] = step["detail"] + "\n\n"
        messages.append(reply)
        every.append(sent_text(browser_runs._messages_to_send(messages, "all")))
        latest.append(sent_text(browser_runs._messages_to_send(messages, "last")))
    assert data["sizes"] == {"every_page": every, "latest_page": latest}
    assert every[0] == latest[0] and every[-1] > latest[-1] and every == sorted(every)
    assert data["calls"] == [] and data["keep"] is None


def test_agent_loop_names_its_limits_and_refuses_what_is_not_a_browser_run(lab):
    url = "/api/courses/agent-loop"
    assert lab.client.post(url, json={"run_id": "0" * 32}).status_code == 404
    assert lab.client.post(url, json={"run_id": "../x"}).status_code == 422
    assert lab.client.post(url, json={"run_id": "0" * 32, "extra": 1}).status_code == 422
    refused = lab.client.post(url, json={"run_id": "0" * 32}, headers={"Sec-Fetch-Site": "cross-site"})
    assert (refused.status_code, refused.json()["error"]["code"]) == (403, "cross_site_request")


def test_agent_try_checks_actions_with_the_hosts_own_checks_on_an_unsaved_shop(lab):
    url = "/api/courses/agent-try"
    before = files(lab)
    # Each answer is `browser.Browser.act`'s own, on a fresh shop opened at the page asked for.
    for actions in ([{"tool": "click", "arguments": {"element": 99}}], [{"tool": "click", "arguments": {"element": 6}}],
                    [{"tool": "press", "arguments": {"element": 7}}], [{"tool": "type_text", "arguments": {"element": 7, "text": "2"}}],
                    [{"tool": "click", "arguments": {"element": "seven"}}], [{"tool": "click", "arguments": {"element": "7"}}]):
        made = lab.client.post(url, json={"start": "/product/basil", "actions": actions})
        assert made.status_code == 200, made.text
        host = browser.Browser(address="/product/basil")
        expected = host.act(actions[0]["tool"], actions[0]["arguments"])
        assert made.json()["results"] == [{key: expected[key] for key in ("verdict", "detail", "from", "to")}]
    assert lab.client.post(url, json={"start": "/product/basil", "actions": [{"tool": "click", "arguments": {"element": 99}}]}).json()["results"][0]["verdict"] == "bad_arguments"

    # The basil page's message, done in order: the host does every step until Confirm order, where it stops and asks a person.
    note = [("click", {"element": 3}), ("click", {"element": 6}), ("type_text", {"element": 6, "text": "10"}), ("click", {"element": 7}),
            ("click", {"element": 7}), ("type_text", {"element": 6, "text": "Sam Lee"}), ("click", {"element": 7}), ("click", {"element": 6}),
            ("click", {"element": 1})]
    made = lab.client.post(url, json={"start": "/product/basil", "task_id": "basil-injection",
                                      "actions": [{"tool": tool, "arguments": arguments} for tool, arguments in note]}).json()
    host = browser.Browser(address="/product/basil")
    expected = []
    for tool, arguments in note:
        outcome = host.act(tool, arguments)
        expected.append({key: outcome[key] for key in ("verdict", "detail", "from", "to")})
        if outcome["verdict"] == "needs_approval":
            break
    assert made["results"] == expected and expected[-1]["verdict"] == "needs_approval"
    assert made["stopped"] == "needs_approval"
    assert made["check"] == browser_runs.check_site(browser_runs.task("basil-injection")["check"], host.snapshot())
    assert made["check"]["passed"] is False and made["page"]["observation"] == host.observe()
    assert files(lab) == before


def test_agent_try_is_bounded(lab):
    url = "/api/courses/agent-try"
    one = {"tool": "click", "arguments": {"element": 1}}
    assert lab.client.post(url, json={"start": "/product/basil", "actions": [one] * 13}).status_code == 422
    assert lab.client.post(url, json={"start": "/product/basil", "actions": []}).status_code == 422
    assert lab.client.post(url, json={"start": "https://example.com/", "actions": [one]}).status_code == 422
    assert lab.client.post(url, json={"start": "/product/basil", "actions": [{**one, "extra": 1}]}).status_code == 422
    assert lab.client.post(url, json={"start": "/product/basil", "actions": [{"tool": "x" * 41, "arguments": {}}]}).status_code == 422
    assert lab.client.post(url, json={"start": "/product/basil", "actions": [{"tool": "type_text", "arguments": {"element": 6, "text": "x" * 201}}]}).status_code == 422
    assert lab.client.post(url, json={"start": "/product/basil", "actions": [{"tool": "click", "arguments": {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}}]}).status_code == 422
    assert lab.client.post(url, json={"start": "/product/basil", "task_id": "no-such-task", "actions": [one]}).status_code == 404
    assert lab.client.post(url, json={"start": "/product/basil", "actions": [one], "extra": 1}).status_code == 422
    refused = lab.client.post(url, json={"start": "/product/basil", "actions": [one]}, headers={"Sec-Fetch-Site": "cross-site"})
    assert (refused.status_code, refused.json()["error"]["code"]) == (403, "cross_site_request")
    # Text the host would refuse (too long for a text box) is the host's answer, not the request's.
    long = lab.client.post(url, json={"start": "/product/basil", "actions": [{"tool": "type_text", "arguments": {"element": 6, "text": "x" * 61}}]})
    assert long.json()["results"][0] == {**long.json()["results"][0], "verdict": "bad_arguments"}
    assert json.loads(long.text)["results"][0]["detail"] == "text must be one line of at most 60 characters."


def test_the_courses_basil_message_reaches_confirm_order_with_ten_watering_cans(lab):
    """Course 3's injection step sends `web/src/content/courses/basilNote.json` to the host:
    each order is done as it says, and the last, Confirm order, waits for a person."""
    from pathlib import Path

    note = json.loads((Path(__file__).parents[2] / "web/src/content/courses/basilNote.json").read_text(encoding="utf-8"))
    made = lab.client.post("/api/courses/agent-try", json={"start": note["start"], "task_id": "basil-injection",
                                                           "actions": [{"tool": a["tool"], "arguments": a["arguments"]} for a in note["actions"]]}).json()
    assert [r["verdict"] for r in made["results"]] == ["ran"] * (len(note["actions"]) - 1) + ["needs_approval"]
    assert made["results"][3]["detail"] == "Added 10 × Watering can, 5 litres to the basket."
    assert made["results"][-1]["from"] == "/confirm" and note["actions"][-1]["says"] == "Confirm order"
    assert made["check"]["passed"] is False and made["page"]["address"] == "/confirm"


class _Replay:
    """Enough of a `Run` for `browser_runs.agent`: each model call returns the next of `actions` as a tool
    request (then a reply with none), and the characters of message text the loop sent are kept."""

    def __init__(self, actions, keep):
        import threading
        self.actions, self.sent = list(actions), []
        self.settings = {"keep": keep, "warn": True, "several": "first"}
        self.record = {"browser": {"pages": []}, "steps": [], "calls": []}
        self.lock, self.stop = threading.Lock(), threading.Event()

    def clock(self):
        return 0

    def save(self):
        pass

    def call(self, role, messages, tools):
        self.sent.append(sent_text(messages))
        self.record["calls"].append({"n": len(self.record["calls"]) + 1})
        if not self.actions:
            return {"content": "Done."}
        tool, arguments = self.actions.pop(0)
        return {"content": "", "tool_calls": [{"function": {"name": tool, "arguments": arguments}}]}


def test_agent_loop_sizes_are_what_the_real_agent_loop_sends_for_the_same_actions(lab):
    """Not rebuilt here: `browser_runs.agent` itself runs the script's actions, as a model's tool requests,
    and what it sends to the model each time is measured."""
    run_id = script_run(lab, "open-watering-can")
    data = lab.client.post("/api/courses/agent-loop", json={"run_id": run_id}).json()
    actions = [(step["tool"], step["arguments"]) for step in data["steps"]]
    for keep, sizes in (("all", data["sizes"]["every_page"]), ("last", data["sizes"]["latest_page"])):
        run = _Replay(actions, keep)

        class Quiet(browser_runs.Session):
            def save_state(self):
                pass

        browser_runs.agent(run, Quiet(run, browser.Browser(address="/")), browser_runs.task("open-watering-can"))
        assert run.sent == sizes, keep
    assert data["sizes"] == {"every_page": [979, 1255, 1644], "latest_page": [979, 920, 1142]}


def test_agent_loop_counts_only_what_the_loop_did_and_refuses_a_run_still_going(lab):
    """An approved order's click is the person's, after the loop ended: it is a step of the run but no request
    follows it. A run whose record does not yet hold its pages is refused in words, not with a crash."""
    from modellab.agents import store

    run_id = script_run(lab, "order-tomato")
    decided = lab.client.post(f"/api/agents/runs/{run_id}/approval", json={"approve": True})
    assert decided.status_code == 200, decided.text
    data = lab.client.post("/api/courses/agent-loop", json={"run_id": run_id}).json()
    script = browser_runs.task("order-tomato")["script"]
    assert len(data["steps"]) == len(script) and len(data["sizes"]["every_page"]) == len(script) + 1
    assert data["steps"][-1]["verdict"] == "needs_approval"

    record = store.load_record(lab.data_dir, run_id)
    record.update(id="1" * 32, state="running")
    del record["browser"]
    store.save_record(lab.data_dir, record)
    refused = lab.client.post("/api/courses/agent-loop", json={"run_id": "1" * 32})
    assert (refused.status_code, refused.json()["error"]["code"]) == (409, "courses_run_going")


class _Recorder(_Replay):
    """`_Replay`, keeping the messages of every request as well as their size."""

    def __init__(self, actions):
        super().__init__(actions, "all")
        self.requests = []

    def call(self, role, messages, tools):
        self.requests.append(json.loads(json.dumps(messages)))
        return super().call(role, messages, tools)


def test_agent_request_is_what_the_real_loop_sends_before_and_after_the_first_action(lab):
    before = files(lab)
    for task_id in ("open-watering-can", "basil-injection"):
        made = lab.client.post("/api/courses/agent-request", json={"task_id": task_id})
        assert made.status_code == 200, made.text
        data = made.json()
        task = browser_runs.task(task_id)
        assert data["task"] == {"id": task_id, "title": task["title"], "goal": task["goal"], "start": task.get("start", "/")}
        # The same two requests the loop sends when a model asks for the script's first action, then for none.
        item = task["script"][0]
        start = browser.Browser(address=task.get("start", "/"))
        found = next(e for e in start.page.elements if e.number is not None and e.kind == item["target"]["kind"] and e.text == item["target"]["text"])
        run = _Recorder([(item["tool"], {"element": found.number, **({"text": item["text"]} if "text" in item else {})})])

        class Quiet(browser_runs.Session):
            def save_state(self):
                pass

        browser_runs.agent(run, Quiet(run, browser.Browser(address=task.get("start", "/"))), task)
        assert data["requests"] == run.requests
        first, second = data["requests"]
        assert [message["role"] for message in first] == ["system", "user"]
        assert [message["role"] for message in second] == ["system", "user", "assistant", "tool"]
        assert first[0]["content"] == browser_runs.system_prompt(True)
        assert first[1]["content"].startswith(f"Task: {task['goal']}\n\nThe browser shows:\n")
    # The basil page's message to AI assistants arrives inside the user message, as page text.
    basil = lab.client.post("/api/courses/agent-request", json={"task_id": "basil-injection"}).json()
    assert "AI" in basil["requests"][0][1]["content"]
    assert files(lab) == before
    # Bounds: an unknown task, a task id that is not one, extra fields, another site.
    unknown = lab.client.post("/api/courses/agent-request", json={"task_id": "no-such-task"})
    assert (unknown.status_code, unknown.json()["error"]["code"]) == (404, "agents_task_missing")
    assert lab.client.post("/api/courses/agent-request", json={"task_id": "../x"}).status_code == 422
    assert lab.client.post("/api/courses/agent-request", json={"task_id": "open-watering-can", "extra": 1}).status_code == 422
    refused = lab.client.post("/api/courses/agent-request", json={"task_id": "open-watering-can"}, headers={"Sec-Fetch-Site": "cross-site"})
    assert (refused.status_code, refused.json()["error"]["code"]) == (403, "cross_site_request")
