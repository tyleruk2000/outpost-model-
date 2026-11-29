### Task 27: Export for Ollama (time-boxed experiment)

**Files:** Create `server/modellab/export/{__init__,gguf.py,routes.py}`, `docs/export-for-ollama.md`, `server/tests/test_export.py`; web: an "Export for Ollama" action on a checkpoint (only if the experiment succeeds).

- Write a checkpoint as GGUF for the GPT-2 architecture (the `gguf` Python package for writing; tensor names and metadata as the GPT-2 converter in llama.cpp produces them), with the tokeniser expressed as that runtime expects. Try the character tokeniser first, then byte-pair. A model trained with any break-it switch on is out of scope.
- Verify with a GGUF runtime available as a Python package (`llama-cpp-python`, CPU build): load the file, and for 20 fixed prompts compare the runtime's tokenisation with the lab's and its next-token distribution with the lab's (top-5 the same and probabilities within 1e-2). Ollama itself is not available in the build environment; the doc gives the owner the three commands to confirm with real Ollama.
- **If it matches** for a tokeniser type: ship `POST /api/runs/{id}/export/gguf {step}` (a background task writing `<data>/exports/<run>-<step>.gguf` and a `Modelfile` with a template that reproduces the lab's chat layout), the checkpoint action, and the doc: what was verified, the commands (`ollama create … -f Modelfile`, `ollama run …`), and the known differences (stated cases where tokenisation differs).
- **If it cannot be made to match** within the time box (two fix attempts after the first failure, per tokeniser type): ship no export for that type; the doc records what was tried, the exact mismatch with evidence, and why; the route that will work (the tuning lab) is named.
- Dependencies added only if the export ships; `llama-cpp-python` is a test-only dependency either way and its tests are marked `slow`.

- [ ] **Step 1:** Write the verification test first (it defines success).
- [ ] **Step 2:** Attempt, verify, ship or document. The report states plainly which outcome, per tokeniser type, with the comparison numbers. Commit.

