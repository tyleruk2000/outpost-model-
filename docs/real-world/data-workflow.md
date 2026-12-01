# From documents to model inputs

[Real-world AI systems](README.md)

A file collection becomes two different things depending on the job.
Training needs examples and a rule for what the model predicts. Search
needs retrievable passages with stable identities and places people can
open. Keep the original document identity in both paths so that a bad input
can be traced back to its source.

## Make a record before changing the text

Imagine the Morrow library receives three files. They are the current PX-17
manual, an older revision of the same manual and a current desk policy.
A useful manifest (a file describing the inputs) can look like this.

| Source ID | Group | Revision | Extracted section | Status |
| --- | --- | --- | --- | --- |
| `manual-px17-2026` | `manual-px17` | 2026 | Use after rain | Current |
| `manual-px17-2024` | `manual-px17` | 2024 | Use after rain | Archived |
| `policy-desk-2026` | `policy-desk` | 2026 | Return desk | Current |

Record where each file came from, its permission or licence, byte
checksum, parser settings and which rows or passages it produced. For PDFs,
retain page numbers where extraction provides them. Inspect a few tables,
headings and accented words before trusting the parser. A neatly formatted
PDF can extract its columns in a different order from the screen.

```mermaid
flowchart TD
  accTitle: One document inventory feeds two workflows
  accDescr: Ingest records retain source identities. The training workflow groups related documents before splitting. The search workflow identifies current passages and publishes an index with source pointers.
  A[Original files] --> B[Extract text and record origins]
  B --> C[Group related revisions]
  C --> D[Assign train, validation and test groups]
  D --> E[Fit text transforms on training groups]
  E --> F[Make token windows for each split]
  B --> G[Select indexable document revisions]
  G --> H[Make passages and retain locations]
  H --> I[Publish the search index]
```

## Split by what would actually be new

When the goal is to generalise to an unseen manual, put all revisions of
one manual in the same group before you divide data. Put translated copies
and examples derived from the same document together where they could
reveal its content. If you need to predict future records, use a time
cut-off that matches the task and check that an earlier record never
contains information added later.

1. Decide the unit of independence first. For the manual task use a
   document family, for a set of customer conversations it might be a
   customer or a conversation thread.
2. Assign entire groups to training, validation and test. A training set
   updates weights, validation helps choose settings and the test set
   estimates performance after you have finished choosing.
3. Learn data-dependent transforms from training only. Examples include
   byte-pair merges, feature scalers and learned normalisation statistics.
   Apply those frozen transforms to validation and test.
4. Make windows or augmented examples inside each assigned split. If
   adjacent windows overlap, both still belong to the same split.
5. Check split intersections by group ID and exact text checksum. Inspect
   suspicious near-duplicates and log exceptions. A checksum alone
   cannot detect paraphrases or a corrected punctuation mark.
   [scikit-learn on leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) ·
   [Group shuffle split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)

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

**Run outside the lab.** Run the following as a local Python 3 script. It assigns three fictional families by hand, then
checks that no family crosses splits. Change the split on the older PX-17
row to `test` to see the audit fail.

**In your editor:** save this complete programme as `split_families.py` in the
folder printed above.

```python
from collections import defaultdict

rows = [
    ("manual-px17-2026", "manual-px17", "train"),
    ("manual-px17-2024", "manual-px17", "train"),
    ("manual-px22-2025", "manual-px22", "validation"),
    ("manual-px31-2026", "manual-px31", "test"),
]
groups_by_split = defaultdict(set)
for source, family, split in rows:
    groups_by_split[split].add(family)

train = groups_by_split["train"]
validation = groups_by_split["validation"]
test = groups_by_split["test"]
assert not (train & validation or train & test or validation & test)
print({split: len(groups) for split, groups in groups_by_split.items()})
```

**Back in the same Terminal:**

```sh
python3 "$modellab_example/split_families.py"
```

When you have finished this chapter's local Python examples, delete the
printed temporary folder in your file manager. Keep it if you want to edit and
repeat the programmes; closing Terminal only forgets the folder variable.

The computed result is one family per split from four files. Three
families are enough to demonstrate the invariant. A report about real
performance needs enough independent examples to cover the expected inputs.
For a complete local tokeniser and model run with whole-document validation,
follow [the standard-tools exercise](../standard-tools.md).

## Decide what the search system is allowed to know

For an evaluation of a library assistant, source documents can be in the
index while evaluation questions and expected answers are held out of prompt
design and tuning. The task is to find facts in those documents. For an
experiment on new libraries, hold out a whole collection from development
and build its index once using the chosen rules. State which task you ran.
Using passages from a document as reference evidence is part of retrieval.
Using held-out questions to choose thresholds is a development decision
that needs a separate final test.

For an index, prefer the current PX-17 manual for present-tense questions.
Keep archive metadata if past versions matter. A search result should show
which revision it came from. When a file is removed, remove its search
records or filter them from serving. A new parser or chunking rule
typically changes downstream identities, so record that revision too.

## Read the lab's own split rule

**Try in this lab.** Open [Datasets](http://127.0.0.1:8321/datasets), build a
dataset from local sample text and examine Data pipeline. Record the sources,
the split rule and split sizes it shows. The usual local text split holds
back the last 10% of each document by characters. A source with a supplied
split can follow a different rule. Model lab's dataset provides training and
validation for measuring a small GPT, and it does not provide the separate
final test protocol above. Use whole-document or whole-family separation
outside the lab when that matches your task.
[Data pipeline](../data-pipeline.md) · [Dataset storage and split source](../../server/modellab/datasets/store.py)

| Failure | What to compare |
| --- | --- |
| A rewritten manual leaks across the split | Number of document families and near-duplicate pairs crossing the boundary |
| A parser drops a warning table | Extracted values and order against a manually checked page |
| A dataset changes between runs | Manifest, source checksums, split membership and tokeniser fingerprint |
| Test examples are too similar to quantify generalisation | Results by family, question type or time period, with counts alongside rates |

Keep the manifest and representative extraction checks with your results.
If an input changes, rebuild the affected artifacts and attach the new
identities to the next experiment before comparing it.
