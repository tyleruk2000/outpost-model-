# Scratch encoder lesson review

Root reviewed the final source independently of the implementer, including the
masked contrastive objective, question/grade records, source passage reader,
paired ranking table, Knowledge handoff, browser assertions and README image.

The lesson starts with a document-search problem, distinguishes the shared
encoder from a separate answer model, and explains stored passage vectors versus
the model's internal learned rows. Its probability-share description agrees
with the actual masked objective: known positives' combined probability mass
determines the loss; unjudged candidates are not invented negatives.

The paired table joins immutable passage IDs, preserves absent grades and absent
returned rows, and shows actual full-space cosine readings. Opening a passage
uses the existing source reader after a click. The handoff requires an explicit
snapshot and pinned run/step; it does not silently move private text or imply
that a new snapshot has the same candidate inventory.

The browser fixture checks the real CPU training path, first update, held-back
question, original passage, matching shared-prefix scores and exact native GPT
input. Its different ranks in four- and eight-candidate inventories are explained
in the guide and implementation record. No claim of broad search quality follows
from one question. The existing raw calculations remain available.

Root inspected the updated authored ranking screenshot: numerical columns,
grades and source controls are readable. The recorded browser checks cover
keyboard input, both themes, reduced motion and 390-pixel table scrolling.
No blocking finding remains. Final repository gates are recorded in the
programme ledger. Whether the owner finds the explanation sufficient remains
unmeasured; that is not replaced by the automated assertions.
