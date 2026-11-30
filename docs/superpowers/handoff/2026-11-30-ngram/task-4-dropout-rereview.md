# Task 4 dropout follow-up review

**Equivalent dropout values — addressed.** At `server/modellab/kinds/gpt_kind.py:944`, the strict GPT loader compares the numeric values of integer or floating-point dropout rates. Both operands must have one of those exact types, so a Boolean cannot stand in for zero. Every other architecture field retains the previous type and value checks.

The HTTP regression at `server/tests/test_ngram_evaluation.py:379` compares the entire paired evaluation result before and after changing the catalogue spelling from `0.0` to `0`. The adjacent refusal cases cover a different rate, Boolean dropout, a floating-point head count and an integer used for a Boolean switch. Each refusal must occur before model construction.

The implementer's report records the equivalent-spelling regression failing before the change, all eight focused cases passing afterwards, and 98 evaluation and snapshot tests passing in 32.65 seconds. I checked the two changed files against their approved copies without repeating the suites.

**Verdict:** Approved. The minor finding is closed. No new issue found in the scoped change.
