# Agents lab

Tickets `lab-lsz.1` to `lab-lsz.4` (epic `lab-lsz`). Proposed 5 December 2026; needs the owner's agreement before building. Reader material already exists in `docs/real-world/agents.md` and `docs/concepts/context.md`; this lab adds runs the person starts and inspects.

## Decisions stated plainly

- **Model.** The owner's installed Ollama models only, chosen explicitly. On 5 December 2026 `ollama list` showed one: `qwen3:0.6b` (522 MB), Ollama 0.40.16. A 0.6-billion-parameter model is expected to be poor at choosing tools and arguments; whether its template supports tool calls is to verify before building. Its failures are recorded and taught, not hidden. A hosted API is not used unless the owner decides otherwise (it costs money and connects out).
- **Tools.** A fixed allow-list, each validated by the host before it runs: `search_notes` and `read_note` over the authored knowledge example (`examples/knowledge_base_notes/`, searched with `server/modellab/knowledge/lexical.py`); `calculate` (parsed arithmetic, no `eval`); `run_python`, which runs only in the coding laboratory's container (`server/modellab/coding_laboratory/session.py`: no network, read-only root, non-root user, 1 CPU, 1 GiB, 180 s) and only after the person approves the exact code; `browser_*` (lab-lsz.4 only). No tool writes outside the run's own folder, sends messages or reaches the internet.
- **Recording.** Every model request and response is saved byte for byte, before parsing, in `<data>/agents/<run_id>/`, with the tool call, the host's validation verdict, the tool result and timings. Ollama's reported `prompt_eval_count`, `eval_count` and durations are kept (the recorder's `server/modellab/recorder/protocol.py` already extracts these). Replay reads the files; it never calls the model or a tool again.

## What exists already

`docs/real-world/agents.md` (tool loop, routing, plan and approval, memory, runnable standard-library examples); `examples/context/request_trace.py` (authored tool round); `server/modellab/knowledge/ollama.py` (verified local model discovery, bounded chat; it currently rejects replies containing `tool_calls`, so tool rounds need a new path); `server/modellab/recorder/` and `web/src/features/recorder/ExchangeEvidence.tsx` (raw exchange evidence for Outpost's own tool rounds); `server/modellab/chat/inspector.py`, `web/src/features/chat/{ContextBar,ContextTokens,ReplyContextPanel}.tsx` (kept and dropped tokens for the lab's own GPT); the coding laboratory runner.

## 1. Context inspector (lab-lsz.1)

**See and do.** Open any saved agent step. A coloured bar shows the request in order: application instructions, tool descriptions, conversation turns, tool results, retrieved passages, each with its source and why the host included it. Below it, the exact JSON sent; **Show the rendered prompt** where it can be observed. A budget bar shows `num_ctx` against Ollama's reported prompt tokens and the output limit, with the stop reason. **Compare with the previous step** highlights what the last tool result added.

**Real and measured.** Total prompt tokens and durations as reported by Ollama for that request. Per-segment token counts only when a tokeniser verified to match the model is available; otherwise segment sizes are shown in bytes and marked "token count not measured". Whether Ollama's reported count shrinks when it reuses a cached prompt prefix is to verify. Cost in money is not shown for local runs.

**Learn.** Context versus weights versus stored memory versus attention cache; truncation; why a dropped turn cannot be attended to.

## 2. Agent patterns (lab-lsz.2)

**See and do.** A list of patterns, each with a fixed task, a flow diagram, a **Run** button and a trajectory view (step, model request, tool call, host verdict, result, tokens, time). Patterns: tool-use loop; reason, act, observe (ReAct); routing (one classification call, then a fixed path); plan then execute; reflection (one self-critique pass); human approval before `run_python`; bounded retries; memory by truncation versus by summary. Each has a deterministic baseline (the same task done by fixed code) beside it.

**Failure fixtures**, each runnable: a note containing an instruction to call another tool (prompt injection through a tool result); an unknown tool name; malformed arguments; a repeated failing call (loop, stopped by the step budget); context overflow at a small `num_ctx`; a step whose wrong result is carried forward (compounding error).

**Evaluation.** A fixed set of tasks with checkers in code (the answer string, the files in the run folder, the tools called). **Run 5 times** reports successes out of 5, mean and range of steps, tokens and wall time. The trajectory view lets the person find where a failed run went wrong.

**Learn.** The patterns by name, when a fixed workflow beats an agent, why evaluation needs repeats.

## 3. Planner, parallel workers and judge (lab-lsz.3)

**See and do.** A fixed task (answer three questions over the notes). The planner call returns a list of sub-tasks (validated as JSON; invalid plans are shown and fail the run). Workers run concurrently, each with its own context. A timeline shows each request's start and end. A judge call scores each answer against a written rubric. Beside it: the single-agent baseline on the same task.

**Real and measured.** Start and end times, tokens and the actual overlap. Whether one Ollama process serves requests in parallel depends on its settings (for example `OLLAMA_NUM_PARALLEL`; to verify), so the Mac may show no speed-up; that is reported as measured. The judge's verdict is compared with the code checker; agreement out of N is shown, including the case where the judge uses the same model as the workers.

**Learn.** Fan-out and gather, aggregation, cancellation, partial results, evaluator-optimiser, and why a judge from the same model can agree with its own mistakes.

## 4. Browser agent (lab-lsz.4)

**See and do.** Goal: "find the course on soil and open unit 1" on authored local fixture pages served by the lab. Each step shows the observation the model received (an accessibility-tree text snapshot, not a screenshot, because `qwen3:0.6b` reads text only), the action chosen, the resulting page and a highlighted target. Completion is checked from the final URL and page content, never from the model saying "done". Fixtures include a wrong link, a missing target, a slow page and a page with injected instructions. A fixed script doing the same task runs beside it.

**Sandbox.** Playwright with a new temporary profile each run, requests intercepted and refused unless they go to the fixture origin; no downloads, no form posts outside fixtures, a step and time budget, **Stop**. Any public-internet browsing is a separate, later, explicit opt-in.

## How it is done in real work, and where the lab's small version differs

Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (2022); Shinn et al., "Reflexion" (2023); Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (2023); Anthropic, "Building effective agents"; Ollama's tool-calling documentation; OWASP Top 10 for LLM Applications (prompt injection); Playwright's `page.route` documentation. All to verify before building. Production agents use far larger models, many more tools, hosted tracing and human review queues; the lab uses one small local model, a handful of tools and local files.

## What will be built (in order)

1. Server `server/modellab/agents/`: Ollama tool-round client (new path beside `knowledge/ollama.py`), raw-exchange store, tool registry with host validation, loop runner with step, time and token budgets and Stop. Tests with a scripted fake Ollama and authored responses.
2. Context inspector reader and web view (lab-lsz.1), reusing recorder evidence components.
3. Patterns, failure fixtures and the repeat-run evaluator (lab-lsz.2).
4. Planner, workers and judge (lab-lsz.3).
5. Browser agent (lab-lsz.4), last.
Each step: Vitest, server tests, keyboard, 390 px, glossary, a guide, and one real run on the Mac recorded in its report.

## Out of scope

MCP servers, Outpost's tools inside the lab, hosted models, internet browsing, agents that edit the owner's files.

## Risks and decisions for the owner

- **Hosted API ever?** Recommended: no for now; reconsider after the local results, with a per-run cost cap.
- **Pull a larger local model (for example a 4B-class model, several GB)?** Recommended: yes as an explicit download the owner starts, so the lab can compare small and larger tool use; the lab does not pull it itself.
- **`run_python` needs Docker and the coding-lab image.** Recommended: keep it optional, with approval each time.
- **Playwright and its Chromium are a new download (size and licence to verify).** Recommended: separate optional install, like the standard-tools project.

## Needs the Mac's model files?

Yes: the installed Ollama model `qwen3:0.6b`, and any larger model the owner chooses to pull.
