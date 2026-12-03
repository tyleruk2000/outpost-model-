# Review training questions beside your documents

Status: proposal awaiting owner approval. Ticket `lab-lf3.6`. This is the missing
browser-authoring workflow; the existing JSONL importer and own-data teaching
journey are already released.

## Purpose and approach

The person has imported their notes and wants to teach an embedding model which
passages answer a question. Plain documents do not supply relevance grades.
Keep the original text, source locations, family assignments and splits fixed.
Add an explicit **Review training questions** action beside a saved corpus.

Recommended: a source-linked question and grade editor backed by the existing
immutable label importer and authoritative validator. A raw JSONL-only editor
would preserve interchange but leave the beginner's main obstacle unchanged.
Automatic model-written labels would introduce another model, uncertainty and
consent requirements, and would not establish human-reviewed relevance. Keep
JSONL import/export alongside the editor; do not invent automatic grades.

## What the person sees

1. **Selected documents:** exact saved corpus/version, source families and Train,
   Validation and Final purpose. Explain that an embedding model ranks passages;
   these grades differ from a GPT's next-token training answers.
2. **Question:** select its existing family/split and enter the question. The
   chosen split cannot be changed to disguise overlap. Show the exact source
   material being judged, including source and passage identity.
3. **Passage table:** each row starts **Not reviewed**. Explicitly choose a grade
   from 0 (unrelated) through 3 (direct answer), using the existing definitions.
   Opening a row shows its original passage/source. Several answers are allowed.
   An ungraded passage is unknown, never an automatic negative.
4. **Review:** show complete versus partial coverage, answer status, provenance
   and actual readiness. The server's existing eligibility rules determine the
   result. A useful answer alone is insufficient for the current training recipe:
   eligible reviewed negatives from other training families are also needed.
5. **Save new bundle:** validate and publish a new immutable label version. Show
   what was saved, what stayed fixed and whether it can train. Open the existing
   Train screen explicitly; saving labels never trains weights.

Learn leads with question → reviewed passage table → ready training pairs →
training → held-back evaluation. Technical detail exposes family, overlap,
inventory and eligibility evidence. Developer detail supplies matching JSONL
and reproducible commands using the same validator.

## State and boundaries

- Draft edits remain in the current tab until explicit Save or JSONL export.
  Warn before discarding unsaved changes during in-app navigation. No silent
  durable draft or autosave service is introduced in the first version.
- Editing saved labels begins a new question/bundle version and preserves the
  previous version. Bind `base_bundle_id`, corpus ID and inventory digest.
  Refuse changed/deleted bases rather than silently rebasing.
- Reuse `embeddings/corpus.py` eligibility/overlap checks and `store.py` label
  import. A bounded non-publishing validation adapter can return readiness;
  do not implement a second eligibility algorithm in JavaScript.
- Private source access and export retain explicit consent. Keep final-case
  authoring in a deliberate held-back section outside training setup. Train
  previews never reveal final questions or use their outcomes to choose a recipe.
- Fix family/split assignments to the saved corpus. Invalid family, near-match,
  version, coverage or answer-status combinations explain the concrete conflict.
- No external grading, network request on page open, generated labels or model
  execution. Model work remains behind the existing explicit actions.
- Use existing table, form, state and design-token components; keyboard access,
  390 px containment and both themes are release requirements.

## Acceptance

Use disposable authored Markdown documents with two training families and
separate held-back families. Author questions and explicit useful/unrelated
grades, show incomplete and eligible states, save and revise without changing
older bundles, and round-trip the JSONL interchange. Start a real scratch run
from the resulting eligible pairs and inspect its exact saved evaluation pair.
Verify invalid/stale/private/final states, zero automatic model execution,
original source hashes, actual reader values, keyboard and both width/themes.
Independent review and repository gates precede release. Do not claim that a
successful fixture establishes broad retrieval quality or novice comprehension.
