"""A narrow model for a search box (ticket lab-6t3).

The lesson asks whether a small model trained here corrects a slip in one typed word
better than a rule like Outpost's "Did you mean", and how a person would know. Phase 1
holds the words and passage counts (`words.py`), the rule written again (`rule.py`), slips
made by code (`slips.py`), the split by word and the training lines (`examples.py`), the
counted arm (`counted.py`), the authored test and its checks (`authored.py`,
`authored_test.json`) and the scores (`evaluate.py`). The design is
`docs/superpowers/specs/2026-12-28-narrow-model-for-outpost-design.md`.
"""
