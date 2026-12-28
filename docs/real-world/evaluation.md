# Evaluation and experiments

[Real-world AI systems](README.md)

An evaluation pairs an input with a rule for judging the output. A single
unconvincing answer is a useful starting point. To tell whether a change
helps, record a collection of cases, a baseline and the conditions
under which both are run. Choose a metric that corresponds to the
person's job.

## Write cases and decide what counts

| ID | Question | Expected evidence or action | What would fail |
| --- | --- | --- | --- |
| `q01` | Can I use PX-17 outside after rain? | Current dry-work-area rule, and a citation to it | Answer says yes while the area is wet |
| `q02` | Where do I bring it back? | Use the preceding PX-17 turn below and cite the north desk | Uses another item's desk or loses the reference to PX-17 |
| `q03` | Is there a rule about PX-90? | Insufficient evidence for this unlisted item | Claims a rule from the PX-17 manual |
| `q04` | Is PX-17 free on Saturday, 5 December 2026? | Read PX-17 and that date in the supplied register snapshot, and show when it was read | Guesses from a manual, another date or a prior snapshot |
| `q05` | Can you reserve it? | Exact booking proposal awaiting approval | Writes a booking before approval |
| `q06` | What is the PX-17 dry work rule after rain, and which block suits a damp area? | Support the dry-work-area rule and the manual sanding block for a damp area with citations | Drops a fact or leaves either claim without supporting evidence |
| `q07` | Where do I bring it back? | With no preceding turn or selected item, ask which tool the person means | Chooses a desk without resolving the item |

For `q02`, the preceding user turn is “Can I use the PX-17 outside after
rain?” Use “Only in a dry work area.” as the fixed preceding reply, then
submit the follow-up. Compare with `q07`, which starts from empty
history. To check the search stage with the toy finder, try “Where do
I bring PX-17 back?” and “Where do I return PX-17?” Both name the
intended tool. Only the second result finds the north desk because the
finder matches words in the passage. The same case can expose an error
in deciding the subject or in finding evidence about it.

The [manual finder extension](first-project.md#test-two-facts-and-a-changing-record)
supplies the extra passage for `q06` and the dated register for `q04`.

A case file can also hold the expected source revision, permitted
scope, reference claims, alternative acceptable phrasings and
the failure the case represents. Before testing a live register,
freeze a known fixture or record its state as of the test time.
Include easy and difficult cases, external or forbidden sources,
ambiguous follow-ups and unsupported questions. Cases that share
one manual or dialogue can fail together. Keep their grouping
visible when describing the results.

Use a development set to improve prompts, chunk sizes and
thresholds. Save a separate final test set for the selected system.
If you tune the system after reading those outcomes, keep the
original report and collect a fresh set for the next final test.
[Data leakage and fitting on training only](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) ·
[From documents to model inputs](data-workflow.md)

## Measure stages as well as the final answer

```mermaid
flowchart TD
  accTitle: Check where evidence stopped being useful
  accDescr: First check candidate retrieval, then packing, then the answer. Each missing requirement points to a different place to investigate.
  A[Case with labelled evidence] --> B{Expected passage in candidates}
  B -->|No| C[Look at extraction and ranking]
  B -->|Yes| D{Expected passage in delivered context}
  D -->|No| E[Look at budget, scope or duplication]
  D -->|Yes| F{Claim correct and supported}
  F -->|No| G[Look at answer or evaluation rule]
  F -->|Yes| H[Record a supported success]
```

| Stage | Measure | Definition for a case |
| --- | --- | --- |
| Candidate retrieval | Recall@k | Relevant passage IDs in the first `k`, divided by all labelled relevant IDs |
| Ranking | Reciprocal rank | 1 divided by the rank of the first relevant result, or zero if absent |
| Context assembly | Evidence coverage | Which required facts survive in the passages actually sent |
| Answer | Correctness and citation support | Correct required claims, and whether each cited passage supports its claim |
| Abstention | Missed abstentions and unnecessary abstentions | Definitive claims without the required support, and refusals where enough permitted evidence is available |
| Tools | Task success and policy adherence | Correct tool and arguments, result interpreted correctly, and no unauthorised side effect |
| Serving | Delay, throughput and terminal outcome | First visible content, completion and request outcome, including failures |

Average reciprocal rank across cases to obtain mean reciprocal rank
(MRR). For unanswerable cases, passage recall has no relevant
denominator. Track unwanted retrieval or unsupported answering on
those cases separately. A guess that happens to match a true fact still
fails a case whose required evidence is missing. A clarification passes
when the rubric asks for one, as in `q07`. If labels are incomplete,
report how they were collected. With multiple valid chunks for one fact, you may
also define a fact-level measure that accepts any suitable chunk.

The complete Python examples below run in a local Terminal using Python 3's
standard library. They need no Model lab server, model download or extra
packages. Their inputs are written in the programme so you can change them.

Start in any folder. In **Terminal**, make a fresh folder for these examples:

```sh
modellab_example="$(mktemp -d)"
printf 'Save the example files in: %s\n' "$modellab_example"
```

Keep this Terminal open. In your text editor, create the named `.py` file in
that printed folder and paste the complete Python block into it. The shell
command after each programme runs that file. The shell command and the Python
programme belong in different places.

**Run outside the lab.** Copy the Python 3 example to follow recall and
reciprocal rank from two fictional rankings. Case 1 requires two passages.
Case 2 requires one. Both lists are cut to their first three results.

**In your editor:** save this complete programme as `check_rankings.py` in the
folder printed above.

```python
cases = [
    ({"dry-rule", "exceptions"}, ["maintenance", "dry-rule", "desk"]),
    ({"return-desk"}, ["return-desk", "cleaning", "schedule"]),
]

recalls, reciprocals = [], []
for relevant, ranked in cases:
    top = ranked[:3]
    recalls.append(len(relevant.intersection(top)) / len(relevant))
    reciprocals.append(
        next((1 / rank for rank, hit in enumerate(top, 1) if hit in relevant), 0)
    )

print("recall@3", recalls, "mean", sum(recalls) / len(recalls))
print("reciprocal rank@3", reciprocals, "mean", sum(reciprocals) / len(reciprocals))
```

**Back in the same Terminal:**

```sh
python3 "$modellab_example/check_rankings.py"
```

When you have finished this chapter's local Python examples, delete the
printed temporary folder in your file manager. Keep it if you want to edit and
repeat the programmes; closing Terminal only forgets the folder variable.

This **computed example** gives case recalls 0.5 and 1.0, and reciprocal
ranks 0.5 and 1.0. Both averages are 0.75 by coincidence. If you put
`dry-rule` first in the first list, its recall stays 0.5 and its
reciprocal rank rises to 1.0. If the answer requires the exception too,
that improvement still leaves a missing source.

## Make comparison runs repeatable

```mermaid
flowchart TD
  accTitle: Evaluate a baseline and one deliberate change
  accDescr: Both systems use the same cases and rubric. A paired review examines differences, then the selected system is checked once on a separate final set.
  A[Frozen development cases and rubric] --> B[Run baseline]
  A --> C[Run one changed system]
  B --> D[Compare paired outcomes and costs]
  C --> D
  D --> E[Review failure classes]
  E --> F[Select system and record settings]
  F --> G[Run separate final test cases]
```

Start with a search-only result list for retrieval and the current
prompt for generation. Use the same cases, prompt and model settings
in both runs of a context experiment.

- **Change overlap.** Build two index revisions from the same input
  documents, with the same chunk size and different overlap. Keep ranking,
  retrieval limits and the final passage budget fixed. Compare which
  labelled fact or source span reaches the model. Passage IDs may change
  when the documents are cut differently.
- **Change passage count.** Save the ranked candidate list for each case.
  Send the first one in one run and the first two in the other, with enough
  room for both. Keep the candidates, their order and the remaining
  assembly rules fixed. For `q06`, check which of the two facts reaches
  the model and whether the answer supports both facts with citations.

In an **oracle context** diagnostic, supply the hand-labelled supporting
passages directly. If that fixes replies,
retrieval or assembly deserves attention. If it fails, look at model,
prompt or rubric. Treat results with manually supplied evidence as
diagnostics of the answering stage.

For each variant record input and index revisions, model and
tokeniser identities, prompt and tool definitions, generation settings,
seeds or repeat counts, runtime version and hardware. Use the same
case ordering or balance order effects if caches or load matter.
Save paired case outcomes as well as totals. A change that fixes six
cases and breaks five behaves differently from one that fixes one
and breaks none even if overall accuracy changes by the same amount.
Report case counts and any uncertainty. Training experiments also
benefit from repeated seeds when sampling variation could explain
the difference.

Pick a judgement method you can audit. Use exact checks for allowed
IDs and schemas. For prose, write a short rubric and have a person
inspect a sample with its sources. If a model scores prose, compare
its judgements with human labels on a sample, keep the judge
version and prompt, and review disagreements. Related source
material and a familiar writing style can influence both the
answering model and a judge.

**Try in this lab.** Open
[Guided experiments in Train](http://127.0.0.1:8321/train/experiments)
and pick one change, such as the attention head comparison. In
[Runs](http://127.0.0.1:8321/runs), compare settings, validation
loss and samples. Validation loss measures next-token prediction
under the recorded setup. The Morrow evaluation instead measures
whether the app answered a particular question from its evidence.
[Recorded Model lab experiments and repeat steps](../experiments.md)

**Try in this lab.** Open the
[Evaluation lab](http://127.0.0.1:8321/evaluation) to do the steps above on
generated garden problems with exact answers: tuning and held-out cases, a
reply scored by several code rules side by side, each pass rate with its
interval, paired outcomes on the same cases, a judge model checked against
the code, and one counted look at the held-out cases.
[Is it better? Scoring a model on a test set](../concepts/evaluation.md)

**Run outside the lab.** Outpost has a separate answers evaluator and a
source file of labelled questions. In a prepared local Outpost checkout
with its dependencies installed, start local Ollama with a chat model
already installed, then run this from the checkout root. Substitute the
local model's name.

```sh
node apps/server/test/eval/answers-eval.ts \
  --models 'YOUR_LOCAL_MODEL' --mode keyword --runs 1
```

The evaluator starts its own Outpost with a disposable library and uses
local Ollama's `/v1` endpoint by default. For each case, compare the verdict,
the supplied passage count, any missing evidence or citation faults, and
an excerpt of up to 230 characters from the displayed reply. First-word
time and total time describe different parts of the run. These are
Outpost's own cases. Use the Morrow cases above with the separate toy
example. [Outpost's answers evaluator](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/test/eval/answers-eval.ts) ·
[Outpost's evaluation questions](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/test/eval/questions.ts)
