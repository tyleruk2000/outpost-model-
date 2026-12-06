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
