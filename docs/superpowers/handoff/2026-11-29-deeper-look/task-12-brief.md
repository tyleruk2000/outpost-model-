### Task 12: The OpenAI-compatible chat API

**Files:** Create `server/modellab/settings.py`, `openai/__init__.py`, `openai/routes.py`; modify `app.py`, `hosts.py` (only if needed); tests `test_openai_api.py`, `test_settings.py`.

**Interfaces — produces:**
- `settings.py`: `<data>/settings.json`, atomic; `GET /api/settings`, `PUT /api/settings {"openai_api": bool}`; default off.
- `GET /v1/models` → `{"object": "list", "data": [{"id": "lab-<run_id>" , "object": "model", "owned_by": "model-lab", …}]}` for every run with a checkpoint (latest step).
- `POST /v1/chat/completions {model, messages: [{role: "system" | "user" | "assistant", content}], stream?, temperature?, max_tokens?, top_k?, seed?}` → the standard completion object, or with `stream: true` server-sent `chat.completion.chunk` events ending `data: [DONE]`. `user` → "You", `assistant` → "Model"; `system` messages are placed first as plain lines; laid out and cut exactly as `/api/chat` does (reuse its functions). Unknown model → 404 in the OpenAI error shape (`{"error": {"message", "type", "code"}}`); when the switch is off every `/v1` route is 403 in that shape with a message saying where to turn it on. Usage token counts are real.
- The loopback Host/Origin rule applies unchanged; a request with no `Origin` (a server-side program such as Outpost) passes.

- [ ] **Step 1: Failing tests:** off by default → 403; on → models lists the trained run; a completion's text equals `/api/chat`'s reply for the same messages and seed; streaming yields chunks whose concatenation equals the non-streamed text and ends with `[DONE]`; a foreign Host is still refused; unknown model is a 404 in the OpenAI shape; `max_tokens` is honoured; content given as the list-of-parts form (`[{type: "text", text}]`) is accepted.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

