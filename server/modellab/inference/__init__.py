"""Inside a reply: the inference internals lesson (key-value cache, batching, sampling, forced JSON).

Phase 1 holds `cache_lab.py`, the cache measured in process; phase 2 `batched.py` and
`sampling_lab.py`; phase 3 `json_grammar.py`, `constrained.py` and `cards.py`, forced JSON.
Phase 4 runs them for the app: `jobs.py` opens a saved step and prepares a section,
`limits.py` counts its work and sets its time limit, `host.py` and `worker.py` run it in
a child process that sets its own threads (`protocol.py` is what they exchange),
`service.py` holds one job at a time, `store.py` keeps the records and `routes.py`
serves them. The design is
`docs/superpowers/specs/2026-12-28-inference-internals-lesson-design.md`.
"""
