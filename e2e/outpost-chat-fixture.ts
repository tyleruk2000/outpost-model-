import { execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { assertDisposableDataDir } from "./disposable-data.mjs";

/**
 * Outpost chat's real capture files for the end-to-end suite: two recorded turns written into
 * the suite's disposable data folder by the lab's own CaptureStore, from the server's test
 * fixtures. No Outpost, Docker or Ollama process is started.
 */
const python = resolve("../server/.venv/bin/python");
const server = resolve("../server");
const seed = `
import json, sys
from pathlib import Path
from modellab.recorder.capture import CaptureStore
fixtures = Path(sys.argv[2]) / "tests" / "fixtures" / "outpost_chat"
store = CaptureStore(Path(sys.argv[1]) / "captures")
if (Path(sys.argv[1]) / "captures" / "outpost-chat-e2e").exists():
    sys.exit(0)  # The other layout's run already wrote it.
session = store.create("outpost-chat-e2e", {"model": "qwen3:0.6b", "source_revision": "2ff2e7f16f9c621bedce2c154d15fdc171b2ce92"})
for tid, question, name in [("desk", "When does the return desk open on Fridays?", "grounded_request"),
                            ("tools", "How many tools can a member borrow?", "tool_round_request")]:
    session.begin(tid, question)
    connection = object()
    session.attach(connection)
    exchange = session.start_exchange(connection, "POST", "/api/chat", (fixtures / f"{name}.json").read_bytes())
    exchange.headers(200)
    exchange.write(b'{"message":{"content":"Authored reply [1]."},"done":false}\\n{"done":true,"done_reason":"stop","prompt_eval_count":555,"eval_count":5}\\n')
    exchange.finish("complete", None, {"usage": {"prompt_eval_count": 555, "eval_count": 5}, "terminal_observed": True, "stop_reason": "stop"})
    session.detach(connection)
    session.finish(tid, "complete")
`;

/** Writes the recorded session "outpost-chat-e2e" into the suite's data folder, once. */
export function seedCaptures() {
  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const script = resolve(mkdtempSync(resolve(data, "outpost-chat-")), "seed.py");
  writeFileSync(script, seed);
  execFileSync(python, [script, data, server], { cwd: server, env: { ...process.env, PYTHONPATH: server }, encoding: "utf8" });
}

/** An authored answer for the installed-model list. */
export const models = { address: "http://127.0.0.1:11434", version: "authored", models: [
  { name: "qwen3:0.6b", digest: "a".repeat(64), size: 522653767, parameter_size: "751.63M", quantization: "Q4_K_M", family: "qwen3" },
  { name: "qwen3:1.7b", digest: "b".repeat(64), size: 1359293444, parameter_size: "2.03B", quantization: "Q4_K_M", family: "qwen3" }] };

const leftRunning = `
import base64, hashlib, json, sys
from pathlib import Path
data, server, set_id, run_id = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
raw = (server / "tests" / "fixtures" / "outpost_chat" / "grounded_request.json").read_bytes()
when = "2026-12-26T09:00:00.000+00:00"
case = {"id": "c1", "session_id": "outpost-chat-e2e", "turn_id": "desk", "exchange_id": "0" * 32,
        "question": "When does the return desk open on Fridays?", "recorded_model": "qwen3:0.6b", "recorded_digest": None,
        "outpost_revision": "2ff2e7f16f9c621bedce2c154d15fdc171b2ce92", "request_sha256": hashlib.sha256(raw).hexdigest(),
        "request_bytes": len(raw), "request_base64": base64.b64encode(raw).decode("ascii"),
        "settings": {"options": None, "think": None, "stream": True, "tools": 0, "truncate": None, "shift": None},
        "recorded_usage": {}, "passages": 0, "outpost_rule": None}
other = {**case, "id": "c2", "turn_id": "tools", "question": "How many tools can a member borrow?"}
sets = data / "outpost_chat" / "sets"
sets.mkdir(parents=True, exist_ok=True)
(sets / f"{set_id}.json").write_text(json.dumps({"version": 1, "id": set_id, "name": "Left running", "created_at": when,
    "cases": [case, other], "skipped": [], "outpost_questions": None, "outpost_questions_note": None}))
reply = {"content": "The return desk opens at 16:30 on Fridays.", "thinking": "", "tool_calls": [], "done": True, "done_reason": "stop",
         "usage": {"prompt_eval_count": 555, "eval_count": 9}, "timings_ns": {}, "first_token_ms": 300.0, "first_answer_ms": 300.0, "error": None}
result = {"index": 1, "case_id": "c1", "model": "qwen3:0.6b", "state": "complete", "error": None, "http_status": 200,
          "request_sha256": "c" * 64, "request_bytes": len(raw), "response_bytes": 200, "first_byte_ms": 290.0, "total_ms": 900.0,
          "reply": reply, "outpost_grade": None}
run = data / "outpost_chat" / "runs" / run_id
run.mkdir(parents=True, exist_ok=True)
# Saved as running, as a lab closed or killed mid-comparison leaves it: one reply of two.
(run / "record.json").write_text(json.dumps({"version": 1, "id": run_id, "set_id": set_id, "set_name": "Left running", "created_at": when,
    "state": "running", "error": None, "address": "http://127.0.0.1:11434",
    "models": [{"name": "qwen3:0.6b", "digest": "a" * 64, "size": 522653767, "parameter_size": "751.63M", "quantization": "Q4_K_M",
                "memory": None, "warm_up_result": None}],
    "order": "model_by_model", "warm_up": False, "results": [result]}))
`;

/** Writes a case set and a comparison saved as "running" that no run in the lab is behind (lab-xyv). */
export function seedLeftRunning(setId: string, runId: string) {
  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const script = resolve(mkdtempSync(resolve(data, "outpost-chat-")), "left-running.py");
  writeFileSync(script, leftRunning);
  execFileSync(python, [script, data, server, setId, runId], { cwd: server, encoding: "utf8" });
}
