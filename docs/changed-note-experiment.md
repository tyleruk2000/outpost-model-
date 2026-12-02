# Change a note, then ask again

[Open the changed-note experiment](http://127.0.0.1:8321/knowledge/changed-note). The question is “How many servers does Falcon have?” The original note says 3. A second edition says 5. An owl crosses a garden in both editions. Try predicting which passage search will find and what the model will say.

```mermaid
flowchart LR
  A[Import a local note] --> B[Publish a searchable snapshot]
  B --> C[Ask the fixed question]
  C --> D[Read selected passages]
  D --> E[Inspect temporary model input]
  E --> F[Generate with the same saved model]
```

## Follow the edit

1. Import the lesson notes and publish the original edition. The dataset stores the text. The snapshot copies the prepared records and counts the words in their passages. You can also select a ready local dataset, including a manually imported note export.
2. Pin an existing saved GPT step or explicitly connect to an installed local Ollama model. Its revision or digest stays on screen. Each search uses word matching (BM25) and selects up to two passages. Generation uses temperature 0, seed 0 and eight new tokens per arm.
3. Predict the outcome, run the original search and read its returned text. Preview both model inputs, then generate. One input contains only instructions and the question. The other adds selected text. The lab saves the actual replies even when they fail to answer.
4. Draft the edited edition, then deliberately search the **old** snapshot. Its ID identifies the exact source you queried. Editing a file and importing a draft each leave the old search index available. Generate again to measure what the pinned model says with that old source.
5. Publish the edited edition. The active snapshot switches only when the preparation job succeeds and its saved digest matches the reviewed draft. Search and generate again. The no-passages control runs again with each pair of answers. Compare its repeat with the original control.
6. Try removing Falcon from a new draft. The garden note remains. For the default question this edition has no matching words, so search returns an empty result. You can continue with that measured observation or explicitly run a model-only answer. The earlier files and replies are still available.

| What to inspect | What the evidence tells you |
| --- | --- |
| Source records | Changes to each named training or validation record. The last tenth of each authored document is held back for validation. Search considers both splits. A new chunk ID alone cannot show that its text changed. |
| Snapshot and search IDs | Which edition actually supplied the passages, even after another edition was published. |
| First input window | Which token IDs entered the native model. A full prompt can exceed a small model’s context. A missing digit in its vocabulary can become an unknown token. Compare the decoded input with the actual passage before interpreting its reply. |
| Local Ollama messages | What the lab submitted to the provider. Its internal tokenisation and retained window are unavailable. |
| Saved model and generation settings | Whether the model choice and sampling controls agree. Generation uses the same model weights without training. Start a new comparison to change a controlled choice. |
| Generated answer | What the model produced. A retrieved note can change while the reply remains the same. |
| Source removal | Later searches use the new edition. Earlier snapshots, model weights and saved conversations keep independent histories. |

**If a native input does not fit**, keep the search as evidence. To try another saved model, start a new comparison and explicitly choose it. **If two passages disagree**, inspect both ranks, the included inputs and the actual reply. Ranking and quoting a source each leave its truth for you to judge.

## Return to saved evidence

Each completed search and generation has a link to its ordinary Knowledge record. The draft, your guess and the collection of links shown together live in this open lesson. Record the attempt IDs to reopen a pair later. **Reopen two saved answer attempts** checks that their sources, question, model and settings match this lesson. Reading those records makes no new predictions. A missing association appears as an error. An interrupted generation can leave a partial attempt in Knowledge history.

## Reproduce the experiment in a terminal

From the repository root, run the fixture below. It creates a temporary lab and a small GPT with a 256-token context. Its training text contains letters, punctuation and both digits. It uses the same three note files as the browser. The test pins one real checkpoint, executes all three two-answer comparisons, compares the retained token IDs and prints the actual generated strings. It also tries a failed refresh, publishes a deletion edition, reopens the original records and checks the checkpoint file’s hash afterwards.

```sh
cd server
uv run --offline pytest -q -n 0 -s tests/test_changed_note_experiment.py
```

For individual commands against a running local lab, see the [Knowledge-base guide](knowledge-base-lab.md). The [terminal reproduction](../server/tests/test_changed_note_experiment.py), [source records](../server/modellab/knowledge/source.py), [search](../server/modellab/knowledge/retrieval.py) and [native generation](../server/modellab/knowledge/native.py) show what each stage computes. The [glossary](glossary.md) explains the model and retrieval terms.
