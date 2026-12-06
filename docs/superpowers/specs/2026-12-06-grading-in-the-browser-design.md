# Grading in the browser for own-document embedding training

Status: decided and built under the owner's delegation (ticket `lab-lf3.6`).
It narrows and replaces the open points of
[the 3 December proposal](2026-12-03-browser-embedding-grades-design.md); where they
differ, this page wins (drafts are now autosaved on the server).

## What the person sees and does

1. On a saved corpus, **Grade in the browser** opens the grading view. A private
   corpus first asks the person to acknowledge that the screen shows their own
   text in full (the same consent pattern as the private export).
2. One question at a time. Above it: a picture of the grades so far (per grade,
   per split), how many questions still have no useful passage, and **what the
   trainer would get**: the usable training questions, known answers and
   unrelated passages, computed by the server with `corpus._eligible`.
3. Below: every candidate passage of that question's inventory, in full, own
   family first. Each has a grade control (0 irrelevant, 1 related, 2 part of an
   answer, 3 direct answer, or ungraded) with each meaning stated, and a line
   saying what this grade will do in training. Keyboard: Up/Down (or J/K) move
   between passages and bring the passage into view, 0 to 3 grade and move on,
   Backspace clears, U or Ctrl/Cmd+Z undoes, `[` and `]` change question.
4. **Add a question**: text and family (the family fixes the split). A Train
   question is a training example; a Validation or Final question is held back
   and can only be graded against passages of its own split.
5. Every change is saved as a **draft** on the lab's server within a second; the
   screen says when the draft was last saved, and in-app navigation is blocked
   while a change is unsaved. **Save as a new version** runs the corpus's own
   validator and publishes a new bundle. The page shows what changed from the
   version it started from. The earlier version is never changed or deleted.
   Each draft write names the draft revision the tab last saw; the server refuses
   a stale one (another tab saved newer work) and the tab asks the person to
   reload, so one tab never silently writes over another's grades.

## What they learn (text beside the controls, sourced)

- A **relevance judgement** is one person's grade for one question and one
  passage; a file of them is called qrels in TREC (trec.nist.gov/data/qrels_eng).
  TREC treats an unjudged document as irrelevant; this lab keeps it unknown.
- **Graded relevance** uses several levels instead of relevant/not relevant
  (Järvelin and Kekäläinen 2002, via the Wikipedia DCG article).
- Retrieval training compares a question with **positives** and **negatives**
  (DPR, Karpukhin et al. 2020, section 3.2). DPR calls passages that look like a
  match but lack the answer **hard negatives**. Here a reviewed grade 0 is a
  negative only if `_eligible` allows it.
- In the lab's contrastive loss, a usable answer's share of the score is raised
  (pulled closer) and a usable unrelated passage's share is lowered (pushed
  apart); grade 1 and ungraded passages take no part. Linked lesson:
  `embedding-training.md` sections 5 and 6.
- **Leaks**: held-back questions see only their own split, and their grades never
  enter training (`_eligible` returns nothing for them).
- **How many is enough**: the lab has measured no threshold. The trainer needs at
  least one question with one usable answer and one usable unrelated passage.
  Each held-back question is a single data point. Inter-annotator agreement is
  left out: it needs a second grader, which this screen does not have.

## Real and measured

Every count on the screen comes from the server: grade counts from the draft,
readiness from `_eligible`, refusals from `attach`/`_validate_labels`. No number
is estimated in the browser.

## What exists

Immutable content-addressed bundles (`store.publish`), the label-only import
(`decode_jsonl`, new private bundle, previous kept), version rules
(`_relabel_versions`), the validator and the eligibility rule (`corpus.py`), runs
that pin a `pair_bundle_id`, and the read-only `Grades.tsx`.

## What is built

- `embeddings/grading.py`: turn a draft into query and judgement records (new
  question versions only when a question or its grades changed, earlier sources
  kept for unchanged grades, browser grades recorded as `reviewed`), readiness,
  summary, the change list, and a drafts store under
  `embedding_corpora/drafts/<base bundle>.json`.
- Routes: `GET .../{id}/grading`, `PUT .../{id}/grading/draft` (save draft,
  return readiness), `DELETE .../{id}/grading/draft` (only by the Discard
  button), `POST .../{id}/grading/save` (publish via the same `attach` and
  `publish`; the result is private, as a label-only import is).
- `GradingEditor.tsx` in the corpus screen, with controls, glossary, guide text,
  Vitest and Playwright tests.

## Out of scope

Editing or deleting existing question text, changing families or splits,
deleting versions, model-suggested grades, a second grader and agreement
statistics, and grading for the built-in pinned Outpost corpus beyond what the
same editor allows.
