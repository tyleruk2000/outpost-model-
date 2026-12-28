"""Going deeper: distillation and synthetic data (ticket lab-asr.4).

A large local model (the teacher, `qwen3:1.7b` in Ollama) labels search queries for a
tiny one. Phase 1 holds the task as data (`task.py`), the authored sets the teacher never
wrote (`authored_test.json`, `outside.json`), the keyword rule the teacher must beat
(`rule.py`), the labelling call and its read-out of the teacher's label probabilities
(`teacher.py`), and the teacher check on the development split (`check.py`). The design
is `docs/superpowers/specs/2026-12-28-distillation-lesson-design.md`.
"""
