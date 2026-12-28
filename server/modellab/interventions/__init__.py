"""Intervening in a model: copy one activation from one prompt's run into another's.

The lesson "Swap one activation" (design: `docs/superpowers/specs/
2026-12-28-intervening-in-a-model-lesson-design.md`). `hooks.py` reads and replaces
activations with PyTorch hooks on a model built for one request, `metric.py` holds the
arithmetic, `pairs.py` decides whether a pair of prompts is usable, `suggest.py` looks
for a usable corrupted prompt, and `job.py` runs the passes on one exact saved step.
"""
