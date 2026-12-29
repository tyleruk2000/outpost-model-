# Going deeper: intervening in a model (activation patching)

Design for ticket `lab-asr.5` (epic `lab-asr`, "Going deeper"). Written 28 December 2026
by a design agent with the owner away; the owner delegated design and build ("I trust you
to design and build all this so go with what you think"). It is a design only: no product
code. Where the brainstorming skill would ask the owner, the call is made, marked
**(call)**, and listed under "Decisions taken, for the owner to overrule". Every statement
about the lab was read in the code on `main` at `c391f6eb`. Every number marked **probe**
was measured on this Mac on 28 December 2026 by throw-away scripts that import the lab's
own model and training code (kept in the session scratchpad, not in the repository), on a
machine shared with other agents (load average 13 to 91); they are
design evidence, not page evidence, and phase 5 records the page's own. Outside claims
(papers) were not read: nothing connected out. They are listed under "Outside claims" and
stay off the page until a phase reads and quotes them with a date.

## Intent

The owner's words (28 December 2026): "Interpretability, one level down. The Model
microscope shows what a model computes. The next step is intervening: swap an activation
from one prompt into another and watch the answer change, which is how researchers show a
part of a model causes a behaviour rather than just correlates with it."

**The question a learner asks:** "The microscope shows me numbers inside my model that
line up with its answer. How do I find out which of them the answer actually depends on?"

**Afterwards the person can:**

1. Write a pair of prompts that differ in one fact, check that the pair is usable on their
   model, and say why an unusable pair would draw a meaningless map.
2. Read a patching map: for each place in the model, how much of the clean answer comes
   back when only that one activation is copied in from the clean run.
3. Point at a place where an activation differs between the two prompts (or a probe reads
   the fact from it) but copying it changes nothing, beside a place where copying it flips
   the answer, and say what each shows.
4. Say why switching a part off (zero or mean, the lab's existing ablation) and patching
   it answer different questions, with a measured case where they disagree.
5. Train a small model on a copying task in the lab and find where the copy happens, or
   find that their own model shows nothing localised for their pair, and say so honestly.

## What exists today (read at `c391f6eb`)

| Part | Where | What it does | What this lesson takes from it |
| --- | --- | --- | --- |
| The person's GPT | `server/modellab/model/gpt.py` (`GPT`, `Block`, `CausalSelfAttention`, `MLP`, `PRESETS`: Tiny 2 layers × 2 heads × 64 wide, context 64; Small 4 × 4 × 128, 128; Medium 6 × 6 × 288, 256) | The forward pass, written out. `Capture` reads token and position embeddings, every layer's attention pattern and the residual stream after the embeddings and after each block (`resid`, n_layer + 1 entries) | The model patched. Its module boundaries are where the hooks go (below); `gpt.py` is not edited |
| Writing into a forward pass (ablation) | `server/modellab/model/edits.py` (`Edits`, `LayerEdits`, modes `zero` and `mean`; kinds `head`, `mlp`, `attn_bias`); `GPT.forward(edits=)` | Replaces a head's output before the output projection, an MLP's output or an attention bias, with zeros or with its mean over **this prompt's** positions. The only place in the lab that already writes into a forward pass | Used unchanged for the ablation columns, so the lesson's ablation numbers are Explore's |
| Switch parts off, attribution | `server/modellab/inspect/service.py` (`inspect(..., ablation=)`, `switch_off`), `inspect/attribution.py` (direct effect through the final norm), `web/src/features/explore/SwitchOff.tsx`, `Attribution.tsx`; guide `docs/concepts/attribution-and-ablation.md` | Explore's "Which parts made the answer" and "Switch parts off", on the adapter's cached model (`kinds/registry.py`) | Linked from and to. The guide gains a section; the direct-attribution bars are named as a correlation-style reading (what a part adds directly), not a cause |
| Logit lens, attention, neurons | `inspect/service.py` (layers part), `explore/LayersPanel.tsx`, `lens.ts`, `AttentionPanel.tsx`, `Neurons.tsx`, `inspect/neurons.py` | Readings of one forward pass | The "reading" side of correlation against cause |
| Model microscope prompt reader | `inspect/model_prompt_forward.py` (`_measure`: forward hooks and pre-hooks on a disposable model's `tok_emb`, `dropout`, each `block`, `ln_1`, `ln_2`, `mlp.fc`, `mlp.proj`, `ln_f`, one block's `attn`), `model_prompt_host.py` (`PromptWork.admission`), `model_prompt_provider.py` (15 s deadline, cooperative stop), `model_prompt_types.py` (limits: context 128, width 192, 6 layers, 8 heads, vocabulary 2,048, 2,097,152 parameters, 32 MiB save, 600 million multiply-adds, 1 MiB reply) | Reads exact saved revisions through `checkpoint.evaluation_admission()` → `_observe_eval(prepare, materialise, evaluate, finish, check_stop)`, which hands `evaluate` a **disposable CPU eval model** built from verified weights (`materialise_eval`) and holds the one saved-state slot | The safe path every patch runs through: the hooks are registered only on that disposable model, never on a model Chat or Explore shares. Its readings only read; nothing in the microscope writes into a pass. **Checked in the code (design review, 28 December 2026):** `checkpoint._manifest` builds a new `GPT(shape)` on the meta device for every read and `materialise_eval` assigns the weights into it, so no model object outlives one `run_arm`; the slot is the module-level `checkpoint._slot` lock, taken without waiting (`model_state_busy`, 409); `_observe_eval` reads the **whole** saved file into memory and refuses one larger than the `max_archive_bytes` its caller passes (the decoder's own ceiling is `checkpoint_decode.MAX_FILE_BYTES`, 96 MiB), but its refusal text says "32 MiB" whatever was passed; weights are refused above `checkpoint.MAX_MODEL_BYTES` (32 MiB, Medium's are about 24 to 27 MB). No file under `inspect/` is source-locked |
| Microscope jobs with progress | `inspect/model_token_frequency_jobs.py` (a worker thread holding the shared reader lease, `progress(done, total)`, a stop event, a deadline, a capability ticket, a ready result that expires), `model_projections_jobs.py` (`READY_TTL = 120`, `ANALYSIS_DEADLINE = 45`; start, status, cancel, verify routes) | The shape of a bounded background job behind the microscope | Copied in shape: start, status, cancel, a ready result held for a while, then saved only on request |
| Microscope debugger | `inspect/model_debugger_capture.py`, `model_debugger_process.py` (a child process per capture through `child_exchange.exchange`; start-up "3 to 6 seconds on the owner's Mac under a load average of 30 to 56 on 25 December 2026") | One training step, in a child | Not used: a child's start would cost more than a whole patching map (probe below), and `child_exchange` is one request and one reply, so it cannot report progress |
| Microscope views | `web/src/features/microscope/` (architecture, debugger, embeddings, metrics, prompt, targets, tensors, timeline, token frequencies; `ViewIndex.tsx`; `useSavedObservations.ts` retries a busy slot at 250 ms to 4 s) | Readings of saves | The prompt view and the architecture map link here with the run and step kept |
| Training on a lab-written task | `server/modellab/thinking/steps.py` (`train_arm`: a fresh Tiny GPT trained on the CPU with `get_batch`, `make_optimiser`, `training_step`, `lr_at` and the Train form's Tiny defaults) | The worked-steps exercise | The precedent. This lesson goes one step further and sends its task through Train itself (below) so the model is an ordinary run every screen can open |
| Datasets from text | `datasets/store.py` `create_dataset`, `datasets/sources.py` source `type: "text"` | Makes a dataset from pasted text | The copying dataset is made this way |
| Training | `training/worker.py` (locked by `runtime/gpt2_product/`), `training/loop.py`, Train's queue | Trains a run | Used, not edited |
| GPT-2 | `kinds/gpt2_kind.py` (locked; `load` raises `ability_unavailable`), `fine_tuning/gpt2_*` (locked), `examples/standard_tools/gpt2_*` (locked; `transformers` lives only in that environment, not in `server/`); the GPT-2 product is "off" until the owner activates it (`docs/CURRENT-STATE.md`) | Fine-tuning in a guarded sandbox | **Not usable** for patching here (see "Which models") |
| Ollama models | `knowledge/ollama.py` | Text in, text out | **Not usable**: Ollama returns no activations |
| Components | `web/src/components/Heatmap.tsx` (canvas, diverging scale, keyboard selection, `onSelect`, strongest cells in words), `TableScroll`, `StateViews`, `GlossaryTerm`, `TokenStrip`, `SignedBars`, `CodeExcerpt`, `ReproduceThis`; `microscope/architecture/architectureModel.ts` | Drawing | The maps, the token strips, the flow diagram's shape |
| Glossary | `docs/glossary.md`: Ablation, Activations, Attention heads, Direct attribution, Direct effect, Logit, Logit lens, Residual stream, Unembedding | | Linked; new entries below |

**Already decided elsewhere.** The Deeper look design (`2026-11-28-deeper-look-design.md`,
"Calls the builder made") left this explicitly for later: "Ablation offers zero and
average replacement; attribution is direct effect only. Activation patching between two
prompts is left for a later round." It also ruled out adopting an interpretability
library ("a black box in exactly the place this project exists to open"). This design
keeps that ruling: the patching is about 150 lines of the lab's own code on its own
modules.

**Source locks.** Nothing this design edits is named in a `runtime/*/source-hashes.json`
(checked: every file under `server/modellab/inspect/`, `model/gpt.py`, `model/edits.py`,
`kinds/gpt_kind.py`, `datasets/store.py`, `datasets/sources.py`, `thinking/steps.py`).
`training/worker.py` is locked and is only run, through Train, as every run is. No
locked edit is needed; `python scripts/relock.py --check` stays unchanged. (Design review,
28 December 2026: rechecked against every `runtime/*/source-hashes.json`. The review adds
three edits to shared, unlocked files: the refusal text in `inspect/checkpoint.py`, a
`marks` prop on `components/Heatmap.tsx`, and nothing in `processFlow/` beyond what the
flow design's own phases build. The lesson relies on no behaviour of a locked supervisor:
it starts no child process, and the job is a thread with a cooperative stop, as
`model_token_frequency_jobs.py` is.)

## Goals

1. On one exact saved step of the person's own GPT, take a **clean** and a **corrupted**
   prompt of the same token count that differ in one fact, and two **answer tokens**.
2. Refuse to draw a map when the pair is unusable, and say which check failed, with the
   numbers.
3. Measure the clean run, the corrupted run, and one **patched** run per place: the
   residual stream at every (layer, position); each layer's attention output and MLP
   output at every position; each head's output at all positions; and one chosen head's
   output at each position. Draw each as a heatmap of the share of the clean answer
   restored, every value from the run.
4. Beside it, the **readings**: how much the activation at each place differs between the
   two runs, and, on the copying task, how well a linear probe reads the fact from it, so
   that "differs" and "matters" sit side by side.
5. Beside the heads map, the lab's existing **ablation** (zero and mean) of each head on
   the clean prompt, so the person sees where switching off and patching disagree.
6. A **copying task** the person's model can be trained on in the lab, through Train, with
   pairs the lab writes; and a recorded example of what forms.
7. A **flow diagram** of the three runs, with the one swapped activation highlighted,
   driven by the cell the person chooses.

## Non-goals

GPT-2, Qwen or any model the lab does not hold as its own GPT (see "Which models");
patching attention patterns, keys, queries or values separately; path patching (patching
one route between two parts) and automatic circuit search; steering by adding a direction
(see "Deliberately left out"); sparse autoencoders; gradient-based approximations of
patching; anything over many saves at once (the Timeline is the place for that, later).

## Anti-goals (failure even if it works)

- A map drawn for a pair the model does not get right, or whose two answers the model
  barely separates: its values are a ratio of two tiny numbers and look like structure
  (a probe below drew "0.888 restored" from an untrained model; the design review's check
  on a random Tiny-shaped model with a margin gap of 0.008 drew shares from −3.25 to 5.49).
  The values are not noise (the arithmetic is exact to float precision); they are exact
  shares of a difference too small to change what the model does.
- A sentence that adds shares together. Shares do not add: on the review's random model
  two heads patched one at a time gave −3.25 and 2.38 while both at once gave 1.02, and the
  attention output patched at each position separately summed to 0.40 against 1.02 for all
  positions at once (design review, 28 December 2026). Nothing on the page sums a row or
  says that parts "account for" a share between them.
- Any sentence that says what the model "thinks", "knows" or "means", or that a place
  "stores the fact". The page says what copying an activation did to two scores.
- A claim from papers about larger models presented as what the person's model does, or
  presented at all before a phase has read and quoted it with a date.
- Hooks on a model another screen is using at the same time.
- A heatmap whose colour scale hides that a value went above 1 or below 0.

## Approaches considered

**Where the passes run (call).** (a) On Explore's adapter (`load_adapter`, the registry's
cached model): every preset, already the home of ablation; but that model object is
shared with Chat and Explore, and a forward hook on it would change a reply being written
at the same moment. (b) **The microscope's exact saved-state path** (chosen):
`checkpoint.evaluation_admission()` gives `evaluate` a model built for this request alone
from the verified weights of one exact saved revision, with private-run confirmation,
retention protection and the shared slot already handled. Hooks on it touch nothing else.
(c) A child process per map, as the debugger: isolated, but its start (3 to 6 s measured
by the debugger's comment, more under load) costs more than a whole map (0.17 s for a
Tiny map, probe), and one request and one reply cannot report progress. (b) runs in a
worker thread of the server, as the token frequency job does.

**How to patch (call).** (a) Extend `Edits` with a "replace with this tensor" mode: one
more mode in a file the guide teaches from, and `GPT.forward(edits=)` refuses a cache, so
it would work; but it mixes two experiments in one class and grows `gpt.py`'s edit points.
(b) **PyTorch forward hooks and pre-hooks on the module boundaries `gpt.py` already has**
(chosen), as `model_prompt_forward._measure` and `kinds/gpt_kind.py` already do ("forward
hooks on the model's own modules, so `gpt.py` stays as it is to read"). The hooks are short,
shown as an excerpt, and the places they touch are named in the diagram.

**Where it lives (call).** (a) A tenth microscope view; (b) an Explore panel; (c) **its own
screen, `/intervene`, "Swap one activation", in Look closer** (chosen). It needs two prompts,
three maps, the readings, the flow diagram and the copying task; a microscope view is one
reading of one save, and Explore panels share one prompt. The microscope's prompt view,
its architecture map and Explore's Switch parts off each link here with the run, step and
prompt carried.

**The task where a mechanism is known to form (call).** (a) The person's own text only:
honest, but a Small model on the built-in sample may show nothing localised for most pairs
(not verified; phase 5 measures). (b) A lesson-local trainer, as `thinking/steps.py`: quick,
but the model then exists only inside the lesson. (c) **A copying dataset the lab writes,
trained through Train like any run** (chosen): the model then opens in the microscope (its
attention patterns), Explore and Chat as well, and the lesson's pairs are written by the
same generator. Two forms, because the probes below found they form different mechanisms.

## Words used

The page first says, before any term: "Run your model on two prompts that differ in one
fact. Then run the second prompt again, but copy in one number-vector from the first run,
at one place. If the answer comes back, the model's answer depended on what was at that
place." Then:

- **Activation patching** (new entry): running a model on one input while replacing one
  activation with the value it had on another input, and measuring how the output changes.
- **Clean prompt** and **corrupted prompt** (new entry, "Clean and corrupted prompts"):
  the pair; the clean one gives the answer being studied, the corrupted one differs in one
  fact and gives another.
- **Patched run** (in the activation patching entry): the corrupted run with one
  activation copied in.
- **Logit difference** (new entry): the clean answer's score minus the corrupted answer's
  score at the last position, from the logits (existing entry "Logit").
- **Restored share** (new entry, "Restored share (fraction of the logit difference
  restored)"): (patched − corrupted) ÷ (clean − corrupted) logit differences; 0 means the
  patch changed nothing, 1 means the clean answer's margin came back in full.
- **Site** (new entry, "Site (in a model)"): one place a vector can be read or replaced:
  the residual stream after a layer, a layer's attention or MLP output, or one head's
  output, at one position.
- **Linear probe** (new entry): a small classifier trained to read a property from
  activations; high accuracy shows the property can be read there, not that the model
  uses it.
- **Correlation and cause** (new entry, "Correlation and cause (in a model)"): a reading
  that lines up with an answer, against an intervention that changes it.
- **Mean ablation** (widening "Ablation"): the lab's mean is the average over the prompt's
  own positions (as `edits.py` says), not over many texts; the entry says so.
- **Copying task** (new entry): lines of random letters, then a bar, then the same letters
  again; the second half can be predicted only from the first.
- **Previous-token head** and **induction head** (new entries, phase 4, worded only from
  what the lab measures; the names' origin quoted with a date in phase 6 or the names left
  out).

## What the person sees (`/intervene`, "Swap one activation")

Nine numbered sections. Section 1 starts on the person's own model; section 8 offers the
copying task when their own model shows nothing.

**1. Choose a saved model.** The run and step picker the microscope uses (newest finished
GPT first; exact revision; a private run asks for the same confirmation). Beside it: "Every
number on this page comes from runs of this saved step on this computer's processor." If
the lab has no GPT: the empty state, "No saved GPT yet. Train one on Train, or train the
copying task in section 8", and the recorded example (section 9) still opens.

**2. Write two prompts.** Two text boxes, **Clean** and **Corrupted**, each with its token
strip (`TokenStrip`) underneath, drawn as the model's tokeniser cuts it, the positions
numbered and the differing positions outlined (an outline and the word "changed", not
colour alone). Two answer fields: **Clean answer** and **Corrupted answer**, each one
token; empty means "the model's top token on that prompt", filled in after **Check the
pair** and labelled "chosen by the model". Three starting pairs are offered
**(call)**: one the lab writes from the copying generator (only for a copying-task run,
where it is guaranteed usable), "the last pair you checked" (kept in the browser tab), and
blank.

**3. Is this pair usable?** **Check the pair** runs the clean and the corrupted prompt once
each (two forward passes) and shows every check with its number (table below). If any
check fails, the section says which, why it makes the map meaningless, and what to change;
**Patch** stays disabled and its reason is next to it. No map is drawn.

| Check | Measured | Fails when | What the page says |
| --- | --- | --- | --- |
| Same length | Token counts of both prompts | Counts differ | "The clean prompt is 12 tokens and the corrupted one 13. A patch copies a vector from one position to the same position, so the two must line up token for token." Both strips shown, the first difference marked |
| Within the limit | Count against the model's context and the lesson's 32 positions (call) | Longer | The limit and the count |
| Something changed | Positions where the ids differ | None differ | "The prompts are the same, so there is nothing to restore." |
| One fact | Number of differing positions | More than 3 (call) | A caution, not a refusal: "The map will mix the effects of 5 changed tokens." |
| Two answers | Each answer encodes to exactly one token; the two differ | Several tokens, or the same token | The token pieces; "Choose a single token", or "Both prompts lead to the same answer, so there is no difference to restore" |
| The model gets the clean prompt right | Rank of the clean answer on the clean run | Not rank 1 | "Your model's top token after the clean prompt is "e" (probability 0.31), not "a" (rank 4). A map would show where a wrong answer comes from." |
| The two answers are told apart | Clean logit difference minus corrupted logit difference (the restored share's denominator) | Below 1.0 (call, fixed, not calibrated: see below) | "The two runs differ by 0.002 in the margin between the answers. Every share on the map would be a ratio of two tiny numbers." |
| The corrupted run prefers its own answer | Rank of the corrupted answer on the corrupted run | Not rank 1 | A caution: "the patch can restore the margin without the top token changing back, so look at the restored share, not only at flips." |

**The 1.0 threshold (design review, 28 December 2026).** The first draft said phase 1
"calibrates" it "from the spread of restored shares on fixture pairs"; shares are exact
for a given model and pair, so a spread calibrates nothing, and two builders would set
different numbers. The threshold is a stated choice: a gap of 1.0 between the margins means
the ratio of the two answers' probabilities changes by at least a factor of e (about 2.7)
between the prompts, and the page says so in those words beside the two margins, which it
always prints. Phase 1 measures one thing that bounds it from below: the largest difference
ε between a batched and a one-at-a-time patched margin on fixture models of every preset;
a test then checks 1.0 ≥ 1,000·ε, so arithmetic can move a share by at most 0.001 (the
page's third decimal). If that test fails, the threshold rises to 1,000·ε and the record
says why.

**When most pairs are refused (design review, 28 December 2026).** On a model trained on
prose, most hand-written pairs will fail "told apart" or "gets the clean prompt right"
(not measured; phase 5 counts it on the owner's Small run). The refusal then says why in
the model's terms ("after this prompt your model spreads its guesses: its top token has
probability 0.12"), and offers **Suggest a corrupted prompt**: for the clean prompt as
written, the code tries replacing each position with each of the 20 tokens the model scores
highest at that position on the clean run (at most 32 × 20 = 640 runs, batched, the same
saved model, the same slot), keeps the substitutions after which the corrupted run's top
token differs from the clean run's (those two tokens become the answers), and offers the
one with the largest margin gap, labelled "found by the lab by trying 640 one-token
changes; 31 changed the top token; the largest gap was 6.2" (illustrative numbers). The
count that passed teaches as much as the pair. The person can take it or not; the search
looks only at the two answers' margins, never at any map, so it cannot pick a pair for the
map it draws. The 20 and the 640 are calls; phase 1 measures the time on Small.

**4. Three runs** (the flow diagram, before any map). Three lanes side by side, **Clean**,
**Corrupted**, **Corrupted with one patch**, each a column of boxes in the order the forward
pass runs: tokens → embeddings (token + position) → for each block: attention (its heads
drawn as small boxes) → add → MLP → add → final norm → scores. Each lane ends with its two
answer scores, its logit difference and its top token, all from the runs. The chosen site is
drawn on all three lanes at the chosen position: on the clean lane outlined as "copied from
here", on the patched lane filled as "replaced here", with an arrow between them labelled
"one vector of 64 numbers, layer 1, position 3" (sizes from the save). Everything downstream
of the site on the patched lane is marked "recomputed"; everything upstream "the same as the
corrupted run" (true by construction for the residual stream; for positions before the
change the diagram also says "the same in all three runs", because the model reads only
earlier tokens; for a model trained without the causal mask that sentence is not shown).
The diagram follows the cell chosen in any map (section 5) or chosen with its own layer
and position controls. SVG with a text alternative ("Clean run: margin +8.92, top token l.
Corrupted: −8.87, top r. Patched at the residual stream after block 1, position 11: +8.93,
top l, restored share 1.00.") and a table twin of every box's value that has one.

**Drawn with the shared process flow (design review, 28 December 2026).** The lab's flow
diagrams design (`2026-12-28-flow-diagrams-design.md`, on `main`) owns one component,
`web/src/components/processFlow/`, with `lanes`, an `across` arrow between lanes,
`highlight` (one node per lane) and `tags` ("recomputed", "same as corrupted"), and it names
this lesson as a user. So there is no `ThreeRuns.tsx` drawing: the feature writes an adapter,
`threeRunsFlow.ts` (pure, tested against `interventionsFixture.json`), from the job's result
to three `FlowRecord`s in mode `recorded`. The microscope's architecture map
(`microscope/architecture/`) is not used: it draws one model's static structure as a nested
tree with a camera, not three runs side by side with one swap. The adapter takes its box
names and ids from `architectureModel.ts` so a box can link to the same part in the
microscope. **Fit within 40 boxes a lane:** drawing every head as a box gives
n_layer × (n_head + 4) + 4 boxes, 64 for Medium, over the component's limit (which would
draw the table only). So each block is four boxes (attention, add, MLP, add), and only the
block holding the chosen site draws its heads as boxes: Medium 6 × 4 + 6 + 5 = 35, Small
4 × 4 + 4 + 5 = 25. The margin is a logit, a unit the component's `Figure.unit` list does
not have; this lesson asks the flow design's phase 1 for a unit `score` (or uses
`Figure.text`). Lanes are built in the flow design's phase 4; see "Phases" for the order.

**5. Patch.** **Patch every place** starts the job; a progress bar counts patched runs
("412 of 1,796 patched runs; residual stream done; now attention and MLP outputs"), and
**Stop** ends it with nothing kept. Before Start: the number of patched runs for this
model and prompt length and an estimate of the time from the lesson's own last
measurement on this computer, labelled as an estimate. The maps, each a `Heatmap` on the
diverging scale with 0 neutral, values printed in the hover readout and in the table twin,
the domain fixed at −1 to 1 with any cell beyond it marked by a symbol and listed under
the map ("2 cells above 1: layer 2, position 11, 1.04"). The list says what such a value
means, from the code's arithmetic (design review, 28 December 2026): above 1, "the patched
run's margin is larger than the clean run's: this patch pushed past the clean answer";
below 0, "the patched run's margin is further from the clean answer than the corrupted
run's: this patch pushed the other way". `Heatmap` (`components/Heatmap.tsx`) has a fixed
`domain` and clamps to it, but no mark per cell; phase 3 adds an optional `marks` prop
(a symbol per cell, in the readout and the table as well), with its own tests, for
out-of-range cells and flips. Every map says under it: "Shares do not add up: patching two
places together can restore more or less than the two shares added."

- **Residual stream**: rows "after embeddings", "after block 0", … ; columns the positions
  with their token pieces. A cell is the corrupted run with the residual stream at that
  (layer, position) replaced by the clean run's.
- **Attention and MLP outputs**: two rows per block (what attention added, what the MLP
  added) by position. A model trained without MLPs has attention rows only, said so.
- **Heads**: rows the blocks, columns the heads; a cell is the corrupted run with that
  head's output replaced at **every** position.
- **One head by position**: the head chosen in the heads map, one row by position.

Under each map, in words, the strongest cells (the `Heatmap`'s own text alternative) and
a sentence the page builds only from the values: "Copying the residual stream at position
3 restores the answer at the embeddings (1.00) and at no later layer (largest 0.00); at
position 11 it restores it after block 0 (1.00). So inside block 0, the place where the
answer depends on the change moved from position 3 to position 11." The last sentence is
shown only when the measured pattern is exactly that (rules in "How the sentences are
chosen"); it says where copying works, not what a vector "contains" (design review, 28
December 2026: the draft said "the information moved").

**6. It differs here, but does it matter here?** Two maps of the same shape side by side:
**How different the two runs are** (the relative difference ‖clean − corrupted‖ ÷ ‖clean‖
of the residual stream at each site) and **How much patching restores** (section 5's
residual map). On a copying-task run a third: **How well a probe reads the changed letter**
(held-out accuracy of a linear probe at each site, chance 1 in 26 shown). The page then
picks, from the values, up to two cells of each kind and outlines them on all maps:

- **differs but does not matter**: relative difference at least 0.05 and restored share
  below 0.05 in absolute value (calls, shown on the page with the numbers);
- **matters**: restored share at least 0.5.

with the sentence (numbers from probes 2 and 3): "After block 0, at position 3, the two
runs differ by 0.069 and a probe reads the changed letter there in 400 of 400 test pairs,
but copying that vector into the corrupted run restores 0.000 of the answer, and copying
the corrupted vector into the clean run moves its margin by 0.00. For this pair, the
answer does not depend on that vector. After block 0, at position 11, copying restores
1.001." If no cell qualifies as "differs but does not matter", the page says so; it does
not search other pairs to find one.

**Why the reverse patch, and only here (design review, 28 December 2026).** The draft's
sentence was "no later step of this model reads it from there", shown when the cells to
the right and below also restored under 0.05. Clean-into-corrupted patching shows whether a
vector is *enough* to bring the answer back, not whether anything reads it: if a later step
read the letter from position 3 *and* from position 11 and needed both, copying position 3
alone would restore 0 while position 3 was read. So for the at most two outlined
"differs but does not matter" cells, the job also runs the other direction (the corrupted
run's vector into the clean run: two more runs per cell) and the page says "does not
depend on that vector" only when both directions move the margin by less than 0.05 of the
gap; otherwise it says "copying it alone brings none of the answer back". The maps stay
clean into corrupted (decision 5); this is a check on two cells, not a fifth map.

**Why the probe reads the changed position (design review, 28 December 2026).** At the
changed position itself, the residual stream after any block is the token's own embedding
plus what the blocks added (`gpt.py`, `Block.forward`: `x + attn_out`), so a linear probe
reading the letter there is expected in any model with residual connections, trained or
not. The page says so when it outlines such a cell ("the letter's own embedding is still
in the stream here, carried by the residual connection"), and prefers, when one qualifies,
a cell at another position, where a block must have moved the letter: probe 5's position 4
after block 0 (probe 0.983, patch 0.007) is that kind of cell, and is the stronger example.

**7. Switching off is a different question.** For each head: the restored share when it
is patched (section 5), beside the clean run's logit difference with that head switched
off by the lab's own ablation, zero and mean (`Edits`, as Explore does), and the change
from the clean margin, and the head's **output difference** between the two runs
(‖h_clean − h_corrupted‖ ÷ ‖h_clean‖ over all positions, from the activations the job
already holds). `SignedBars` and a table. The page builds a sentence when a head is needed
but carries none of the difference, in one of two forms chosen by the measured output
difference (design review, 28 December 2026: the draft always said "what it outputs is the
same for both prompts", which is a claim about the head's output that nothing measured; on
probe 2's model layer 1 reads position 11, where the two runs' streams differ by 0.318
after block 0, so its heads' outputs very likely differ):

- output difference below 0.05: "Switching off layer 1, head 0 on the clean prompt lowers
  the margin from 8.92 to 2.85, so the answer needs it. Its output differs by only 0.03
  between the two prompts, so copying it from the clean run restores −0.01."
- otherwise: "… so the answer needs it. Its output differs by 0.41 between the two
  prompts, yet copying it from the clean run restores −0.01: that difference does not move
  the margin."

Both end: "Ablation asks whether a part is needed at all; patching asks whether it carries
what differs between the two prompts." (Numbers illustrative; the page uses its own.)
The mean the lab uses is over the prompt's own positions, so a mean ablation can use
later positions' outputs; the page repeats the guide's warning.

**8. A task where something is known to form** (shown on every model, opened by default
when section 5 found nothing localised). The copying task in two forms:

- **Fixed length**: every line has 8 random letters, a bar, and the same 8 letters.
- **Varying length**: 4 to 12 letters, so the distance back to the letter to copy changes
  from line to line.

**Make the copying dataset** writes the text (20,000 lines, seed shown, about 0.3 MB),
creates a dataset through `create_dataset` with a `text` source, **fits a character
tokeniser on it** (`tokenisers/store.create_tokeniser(..., type="char", ...)`), and links
to Train with the dataset, that tokeniser, the Tiny preset, the seed and the steps filled
in (call: 2,000 for the fixed form, 6,000 for the varying form, from probes 2, 4 and 5; at
2,000 the varying form copied only 667 of 1,400 letters; **corrected in the review of phase 4**:
Train's default learning rate taught the fixed form in 3 of 9 runs, so the link fills in a
learning rate of 0.001 as well; the varying form, measured there, keeps 6,000 updates at 0.001). (Design review, 28 December
2026: the draft made no tokeniser. Train's form offers only tokenisers that are ready on
the chosen dataset (`TrainForm.tsx`), and a BPE tokeniser fitted on this text would merge
letters into pieces, so pairs would no longer line up letter for letter; the form reads
every field, `tokeniser_id` and `seed` included, from the address.) The written pairs
use eight **different** letters in the first half: in the draft's example
`tixlzwxu|tix` the letter `x` comes twice (positions 2 and 6), so on the varying form "the
letter after the last `x`" is ambiguous, which muddles the very contrast section 8 is
for. After training, the lesson offers
"Check a pair the lab writes" (clean "tixlzwxu|tix", corrupted with the fourth letter
changed, answers the two letters) and **Average over 50 pairs**, which runs section 5's
residual and heads maps on 50 written pairs and shows their mean and spread, and the
probe of section 6. It then says what the measurement shows, from the values only, and
for the fixed form, how it differs from the varying form (probes below).

**If the person's copying model does not show the contrast (design review, 28 December
2026).** The two findings this lesson leans on come from one seed each. Which one is
robust differs. The probe reading the letter at its own position is near certain in any
model with residual connections (section 6). The rest is a training outcome: patching
there restoring 0, the copy finishing inside block 0 on the fixed form, and a head being
needed yet carrying none of the difference. Another seed may finish the copy in block 1,
or spread it over two heads. Phase 4 therefore trains each form with seeds 0, 1 and 2
through Train and records, per seed, the residual map's pattern, the heads map and the
ablation margins. The recorded example (section 9) shows the seed it was taken from, and
says how many of the three seeds showed the same pattern. On the person's own run, every
sentence is chosen from their values by the rules, so a run without the contrast gets the
sentences that are true of it ("no cell differs by 0.05 or more and restores under 0.05"),
beside the recorded example, labelled as a different model.

**9. Read it** (progressive disclosure). The recorded example (phase 5), the saved map's
JSON, the excerpts (`patch_hooks`, `restored_share`, `pair_checks`), "Reproduce this" with
a script that loads the save and repeats one patched run with plain PyTorch hooks, and
**Save this map** (a record, Storage row, deletable).

**How the sentences are chosen.** Every sentence in sections 5 to 8 is a template filled
from the measured values, chosen by rules a test checks against fixtures: a sentence is
shown only when its numbers satisfy its rule, and the numbers are printed in it. No
sentence names a mechanism ("induction", "previous-token head") unless phase 4's rule for
it holds on the measured maps and attention patterns, and even then it says "behaves as
the lab's description of a … head on this pair" with the measurements beside it.

## One worked example, end to end (probe values; phase 5 replaces them)

The copying task, fixed form, on the Tiny preset with the Train form's Tiny defaults
(batch 32, learning rate 0.003, warm-up 50, weight decay 0.1, clipping 1.0, dropout 0),
2,000 updates, seed 0, 2 threads, CPU (probe 2, 232.6 s under load 48 to 69). Held-back
copying accuracy: 1,400 of 1,400 second-half letters right (200 new lines, letters 2 to 8
of each copy, teacher-forced, greedy).

| Stage | Source | Operation and why | Output |
| --- | --- | --- | --- |
| Pair | The lesson's generator | Clean `tixlzwxu|tix`, corrupted `tixrzwxu|tix` (fourth letter changed); 12 tokens each; answers `l` and `r` | Checks pass |
| Clean run | The save | One forward pass; logits at position 11 | Margin `l` − `r` = +8.923; top token `l` |
| Corrupted run | The save | The same | Margin −8.872; top token `r` |
| Residual map | 3 sites × 12 positions = 36 patched runs | Each copies one clean vector into the corrupted run | After embeddings: position 3 restores 1.000, every other 0.000. After block 0: position 11 restores 1.001, every other below 0.0005 in size. After block 1: position 11 restores 1.000 |
| Heads map | 2 × 2 = 4 patched runs | Each head's output at every position | Layer 0 head 1: 0.949; layer 0 head 0: 0.062; layer 1 heads: −0.006 and −0.000 |
| One head by position | 4 heads × 12 positions | | All of layer 0 head 1's effect is at position 11 (0.949); 0.000 elsewhere |
| Differs here | The two runs' residual streams | Relative difference per site | After block 0: position 5 differs by 0.164, position 3 by 0.069, position 11 by 0.318; only position 11 restores anything |
| Probe (probe 3, same training) | Clean activations of 1,500 written pairs; tested on 400 others | Linear probe for the changed letter at each site | After block 0, position 3: 1.000 (restores 0.000); position 11: 1.000 (restores 1.000); chance 0.038 |
| Ablation | `Edits` on the clean prompt | Mean ablation of each head | Margin 8.923 falls to 3.536 (layer 0 head 1), 2.852 (layer 1 head 0), 0.392 (layer 0 head 0), 0.398 (layer 1 head 1) |
| Whole map time | Tiny, 12 positions, the maps above (88 patched runs: 36 residual, 4 heads, 48 head by position; and 4 mean ablations; no attention and MLP map in the probe) | | 0.165 s |

What the person reads off, all from the numbers: in this model, for this pair, the
changed letter's effect leaves position 3 and arrives at position 11 inside block 0, and
layer 0's head 1 carries nearly all of it (0.949); positions 4 to 10 differ between the
runs after block 0 (up to 0.164) but copying any of them restores nothing; position 3
after block 0 still holds the changed letter so plainly that a linear probe names it in
every test pair, yet copying it restores nothing; and layer 1's
head 0 is needed (switching it off lowers the margin from 8.92 to 2.85) but carries none
of the difference (patching restores −0.006). Because every line in this form is the same
length, the letter to copy is always 9 positions back, and the measurement is consistent
with a head that looks back a fixed distance (not verified: phase 4 checks layer 0 head
1's attention pattern in the microscope before any sentence says so). The varying form
is meant to remove that shortcut (probes 4 and 5, below).

## Design-time probes (not evidence; not shown on the page)

All on this Mac on 28 December 2026, PyTorch 2.15.0 from `server/uv.lock`, CPU, the lab's
`GPT`, `get_batch`, `make_optimiser`, `training_step`, `lr_at` and
`thinking.steps.train_settings()` for the Tiny defaults. Load average recorded with each.

1. **Untrained model, the unusable pair** (30 updates, loss 3.33). Clean margin 0.026,
   corrupted 0.024. The residual map still drew values such as 0.888 and 0.062, and the
   heads map 0.354 and 0.596: a ratio of two numbers near 0.002 apart. This is why the
   "told apart" check exists. Its threshold of 1.0 is a call, fixed as section 3 says
   (design review, 28 December 2026: not "set from the spread of restored shares").
2. **Fixed-length copying, trained** (2,000 updates): the worked example above.
3. **Fixed-length copying, 50 written pairs, with a linear probe** (the same training,
   148.6 s at load 33 to 53). All 50 pairs passed the checks (clean answer top-1, margin
   gap at least 1.0). The mean residual map was the worked example's exactly: 1.000 at
   (after embeddings, position 3), (after block 0, position 11) and (after block 1,
   position 11), and 0.000 in size at every other cell. Heads, mean over pairs: layer 0
   head 1 0.945, head 0 0.059, layer 1 heads −0.006 and −0.000. Mean ablation on the clean
   prompt, mean over pairs: unablated margin 10.341; layer 0 head 1 4.114, layer 1 head 0
   2.348, the other two 0.277 and 0.288 (per pair the margins vary: layer 0 head 1 gave
   3.54, 2.03, 0.33, 10.21, … , −1.08 on the first ten). The linear probe (1,500 training
   pairs, 400 test pairs, other seeds; chance 0.038) read the changed letter from the
   residual stream with accuracy **1.000 after block 0 and after block 1 at position 3,
   where patching restores 0.000**, 0.517 and 0.502 at position 5 (restores 0.000), and
   1.000 at position 11 after block 0 (restores 1.000). Before the change (positions 0 to
   2) it stayed near chance (0.027 to 0.047). This is section 6's pair of cells, measured.
4. **Varying-length copying** (4 to 12 letters, otherwise the same, 2,000 updates, 147.2 s at
   load 42 to 57): loss 2.609 and only 667 of 1,400 held-back copy letters right. The
   worked-example pair then **fails the checks**: the clean run's top token is `z`, not `l`,
   and the margin gap is 2.81. So 2,000 updates are not enough for this form on Tiny.
5. **Varying-length copying, 6,000 updates, 50 written pairs, with the probe** (203.4 s at
   load 13 to 42; loss 1.833). All 50 pairs passed. A **different map**: the mean residual
   map restores 1.000 at (after embeddings, position 3), **0.985 at (after block 0,
   position 3)** and 0.003 at (after block 0, position 11), then 1.000 at (after block 1,
   position 11). So the changed letter's effect stays at its own position through block 0
   and reaches the last position only in block 1. Heads: layer 1 head 0 0.998, layer 0
   head 1 0.507, the others 0.007 and −0.000. Mean ablation, mean over pairs: unablated
   7.765; layer 0 head 1 0.118, layer 1 head 0 0.488, layer 0 head 0 1.284, layer 1 head
   1 5.113. Layer 0 head 0 is again needed (7.765 falls to 1.284) but carries none of the
   difference (0.007). Probe: 1.000 at position 3 after embeddings and after block 0;
   **0.983 at position 4 after block 0, where patching restores 0.007**; 0.973 at
   position 11 after block 1 (restores 1.000). The fixed form looks back a fixed distance
   inside block 0; the varying form needs two blocks, which is the shape the outside claims
   on induction heads describe (not read; and the attention patterns were not read, so
   the page may not say it until phase 4's rule checks them). This contrast is section 8's
   finding, measured.
6. **Speed of one batch of 32 patched runs at 32 positions** (random weights, vocabulary 65,
   load average 56 to 74): Tiny 13.8 ms, Small 18.2 ms, Medium 53.7 ms with one thread;
   with four threads Tiny 9.1, Small 26.9, Medium 153.3 ms (more threads were slower on the
   shared machine). So a Medium map at 32 positions (1,796 patched runs, below) is about 57
   batches, about 3 s with one thread at that load (worked out from the probe).
7. **Exactness on the trained model**: patching the residual stream at a position before
   the change restored exactly 0.000 (the runs are identical there, because the model reads
   only earlier tokens); patching the residual stream after the last block at the last
   position restored 1.000; patching the embeddings at the changed position restored 1.000
   (with one changed token, that patch makes the corrupted run the clean run). These three
   are tests in phase 1.

## Every figure, and exactly how it is measured

All passes: the exact saved revision's float32 weights on the CPU, `eval()` mode (dropout
off), no key-value cache, one batch per (site kind, layer), `torch.inference_mode()`,
the thread count and load average recorded with the result.

| Shown | How | From where to where | Too few values |
| --- | --- | --- | --- |
| Tokens of each prompt | The run's frozen tokeniser (`prompt_ids`, as the microscope) | Whole prompt, no truncation (a prompt over the limit is refused, not cut) | — |
| Answer token | One token: the text the person typed must encode to exactly one id; or the top-1 id of that run | | — |
| Score of an answer | The logit (raw score) of that id at the **last position** of the run's prompt | `logits[0, T−1, id]` | — |
| Logit difference (margin) | score(clean answer) − score(corrupted answer) | same position | — |
| Restored share | (margin(patched) − margin(corrupted)) ÷ (margin(clean) − margin(corrupted)) | per patched run | Not computed when the denominator is below the "told apart" threshold: the pair is refused instead |
| Flip | Whether the patched run's top-1 token is the clean answer | per patched run | Shown as a symbol, not colour |
| Probability of the clean answer | softmax of that run's logits | | — |
| Residual stream site (layer ℓ, position p), ℓ = 0 … n_layer | ℓ = 0: the output of `model.dropout` (token + position embedding; identity in eval); ℓ ≥ 1: the first element of `model.blocks[ℓ−1]`'s output | vector of n_embd numbers | — |
| Attention output (ℓ, p) | The first element of `model.blocks[ℓ].attn`'s output: after the output projection and its bias, before the block's dropout (identity in eval), which the block adds to the stream | n_embd | — |
| MLP output (ℓ, p) | The output of `model.blocks[ℓ].mlp` | n_embd; absent without MLPs | Row not drawn, said so |
| Head output (ℓ, h) | The input of `model.blocks[ℓ].attn.proj` (the heads side by side after `edit_heads`), columns h·D to (h+1)·D, at every position (heads map) or one (by position). The same quantity `edits.py` replaces and `components()` splits | D = n_embd ÷ n_head numbers per position | — |

**Hook places checked against `gpt.py` (design review, 28 December 2026).** Each tensor
was read in `gpt.py` and patched by the design review's script
(`review_patch_check.py`, session scratchpad, not in the repository) on a random
2-layer, 2-head, width-16 model, one thread:
- `model.dropout`'s output is the stream before any layer norm. Each block's first output is
  the stream after both residual adds (or the MLP's output alone with `use_residual` off).
- `attn`'s first output is after `proj`, its bias and `edit_attn_bias`, and before the
  block's dropout, `ln_2` and the add.
- `mlp`'s output is before the block's dropout and `edit_mlp`, which are identities in a
  run without edits.
- `attn.proj`'s input is `(B, T, H·D)` after `transpose(1, 2).view`, so head h is columns
  h·D to (h+1)·D, as stated.

The script found:
- Patching a position before the change restored exactly 0.
- The embeddings at the changed position, and the last block at the last position,
  restored exactly 1.
- Every head of a layer at every position equalled the attention output at every position
  exactly. There is no bias term to add, because `proj`'s bias is a weight, the same in
  both runs.
- Zeroing a head through the pre-hook matched `Edits` zero ablation with a largest
  difference of 0.0.

One hand case: clean margin −0.242294, corrupted −0.250624, gap 0.008330. Patching layer
1's attention output at every position gave a margin of −0.204878, so the share is
(−0.204878 + 0.250624) ÷ 0.008330 = 5.49, as the script printed. That model's pair would
be refused twice: its clean answer is rank 24, and its gap is under 1.0.
| Relative difference | ‖a_clean − a_corrupted‖₂ ÷ ‖a_clean‖₂ at the site | per residual site | 0 shown as 0; ‖a_clean‖ = 0 shows "undefined" |
| Head output difference (design review) | The same ratio on head (ℓ, h)'s columns of `attn.proj`'s input, taken over all positions at once (the Frobenius norm of the T × D slice) | per head | As above |
| Reverse patch (design review) | margin(clean run with the corrupted vector at the site) − margin(clean), divided by the gap, for the at most two outlined section 6 cells | per outlined cell | — |
| Margin gap threshold | 1.0 on margin(clean) − margin(corrupted); fixed, with the test 1.0 ≥ 1,000·ε (ε measured in phase 1) | per pair | Pair refused |
| Probe accuracy (copying task) | Per residual site; every written pair has 8 letters in each half and changes the fourth, so a position means the same thing in every pair (in both forms of the task). A multinomial logistic regression (26 classes, inputs standardised on the training set, Adam, 300 steps, seed 0) trained on the clean activations of 1,500 written pairs to name the letter at the changed position, scored on 400 other pairs (seeds shown) | | Not offered on other runs: their pairs carry no label set; chance (1 in 26) drawn as a line |
| Ablation margin | `GPT.forward(edits=Edits({"components": [one head], "mode": m}))` on the clean prompt, m in zero and mean | | — |
| 50-pair average | Mean and the 10th and 90th percentile of each cell's restored share over the written pairs that pass the checks; the number that passed | | Fewer than 10 usable pairs: averages not drawn, the count shown |
| Time and conditions | `time.perf_counter()` around the patched runs; `os.getloadavg()` before and after; `torch.get_num_threads()`; whether a run was training | | — |

**Batching and exactness.** One batch holds the corrupted prompt T times (residual,
attention and MLP sites: row r is patched at position r) or once per head. Batched matrix
products can differ from one-row products in the last bits, so the tests state a
tolerance (1e-5 on a margin, to be measured in phase 1) and the probe's 1.001 is shown as
measured (the page prints three decimals and never rounds it to 1).

## Which models

- **The person's own GPT (Tiny, Small, Medium, any tokeniser)**: yes, through the exact
  saved-state path. The microscope's prompt limits (width 192, 2,097,152 parameters)
  refuse Medium; this lesson sets its own limits in its `prepare`, from measurement in
  phase 1 (call: allow Medium if a map stays within the deadline at a load average of 30
  or more; else refuse Medium with the reason). **The archive limit, settled (design
  review, 28 December 2026):** `_observe_eval` takes `max_archive_bytes` from its caller
  and reads the whole file. A Medium full checkpoint is about three times its weights
  (`training/loop.py`, `save_snapshot`'s docstring), about 73 to 80 MB. A finished run's
  last step is always a full checkpoint, because a snapshot at the same step is discarded
  (`loop.py`: "the snapshot is not kept as well"). So with the microscope's 32 MiB, the
  step a person most wants, their finished Medium model, would be refused. The lesson
  passes `checkpoint_decode.MAX_FILE_BYTES` (96 MiB) instead: one read of up to 96 MB,
  freed before the passes. Phase 1 makes `_observe_eval`'s refusal name the limit it was
  given rather than "32 MiB" (a one-line change in `inspect/checkpoint.py`, which no lock
  names), with a test. ~~Weights stay under `MAX_MODEL_BYTES` (32 MiB) for every preset.~~
  (Corrected in phase 2, 28 December 2026: not for large vocabularies. Measured with
  Medium full checkpoints written by a one-update run through Train: a tied vocabulary of
  2,048 makes a 76.3 MiB file, 8,000 a 96.02 MiB file (over 96 MiB, though its weights,
  31.94 MiB, fit), 8,192 a 96.66 MiB file with 32.15 MiB of weights; untied 4,000 makes
  95.97 MiB and 4,096 96.60 MiB. So a Medium full checkpoint passes 96 MiB at about 7,990
  tied or 3,990 untied vocabulary entries, and Medium's weights pass 32 MiB above 8,055
  tied or 4,027 untied. Both limits stay; such a step is refused with why and what would
  fit. See phase 2's "as built".)
- **A model built without residual connections, layer norm, positions or MLPs** ("break
  it" switches): the hooks still apply; the diagram drops the missing parts; without the
  causal mask the "same before the change" sentence is not shown and the exactness test
  is skipped for it.
- **GPT-2 small: no, in this ticket** (decision 4). The server's environment has no
  `transformers`; `kinds/gpt2_kind.py` (locked) refuses to load; GPT-2 runs only inside
  the locked GPT-2 sandbox, which is off until the owner activates it; no GPT-2 weights
  were found in `~/.cache/huggingface` on this Mac (not looked for elsewhere, and the
  owner's `data/` was not opened). Copying GPT-2's weights into the lab's `GPT` class is
  ruled out: GPT-2 uses a tanh approximation of GELU where `gpt.py` uses the exact one
  (not verified against GPT-2's own code; phase 6 reads it), so it would not be GPT-2's
  forward pass.
- **Qwen through Ollama: no.** Ollama returns text and token statistics, not activations.
- **Fresh clone with no runs**: the screen's empty state; the recorded example opens; the
  server tests build fixture runs; nothing skips for want of a model, because the tests
  train their own tiny fixture.

## Cost and limits (each measured before it is fixed)

| Limit | Value proposed | How it is set |
| --- | --- | --- |
| Positions | 2 to 32 tokens (call) | 32 keeps the heatmap columns readable at 390 px with horizontal scrolling inside the map, and Medium's map near 3 s (probe 6) |
| Patched runs per map | (n_layer + 1)·T + 2·n_layer·T + n_layer·n_head + n_layer·n_head·T; at most 2,048 | Medium at 32 positions: 224 + 384 + 36 + 1,152 = 1,796 |
| Work | `forward_macs` (the lab's one estimate) × runs; at most 400,000 million multiply-adds (call) | Medium at 32 tokens is about 195 million per run (worked out from `forward_macs`: 6 × (12·32·288² + 2·32·32·288) + 32·288·65 = 195.2 M with vocabulary 65), so 1,796 runs ≈ 350,000 million |
| Deadline | 60 s (call); **75 s as built** | Phase 2 measured the longest map the limits allow (Medium, 32 positions) five times at load 36 to 48: slowest 18.3 s with the server's 6 threads, so 4 × 18.3 = 73 s, rounded to 75 |
| Clean activations | Kept in memory for the job only: residual (n_layer + 1)·T·C, attention, MLP and the heads' input to the projection 3·n_layer·T·C floats; Medium at 32: 7·32·288 + 18·32·288 = 230,400 floats, 0.9 MB | Cached once per job, so each patched run copies from memory |
| Reply | 1 MiB (as the microscope's observation) | A Medium map is about 1,796 numbers plus the readings, tens of kilobytes (worked out) |
| Saved map record | 256 KiB each, at most 100 records (call) | Same order as `thinking_steps` (2 MiB) |
| 50-pair average | 50 pairs × the residual and heads maps; Tiny only offered by default (call) | Tiny's maps are 0.17 s each (probe), so about 10 s; refused above 120 s estimated |
| Probe | 1,900 forward passes for activations + 300 Adam steps per site | Phase 4 measures; shown with its time |

**Busy machine.** Timing never enters a figure on the maps; the time and load average are
shown beside the result only. The maps themselves do not depend on load (CPU float32, the
same thread count gives the same numbers; another thread count can change the last digits,
and the record keeps it, as `thinking/steps.py` notes for training).

**Holding the slot.** The job holds the microscope's one saved-state slot for its whole
run (seconds), so another microscope view gets `model_state_busy` meanwhile and retries
(`useSavedObservations.ts`, 250 ms to 4 s). The lesson's progress line says "the
microscope waits while this runs". It does not take the lab's training model slot
(`training/auxiliary.py`), as the edge bench does not: it reads a save into memory and
writes nothing a run reads. A training run is not refused but recorded beside the result.

**Restart.** A job is in memory only: a restart loses it, the page's status poll gets
"job not found", and the page says "the lab restarted; patch again". A saved map survives.

## How it fits the architecture

### Server (new package `server/modellab/interventions/`)

- `hooks.py` (excerpt `patch_hooks`): `capture(model, ids) -> Activations` (one clean or
  corrupted pass with forward hooks reading every site above, cloned); `patched_margins(
  model, corrupted_ids, clean: Activations, site_kind, layer, answers, check_stop) ->
  list[float]` (one batch; the hook replaces only the named rows and positions and returns
  the module's output with that one tensor changed; for a block, the tuple `(x, pattern,
  kv)` with `x` replaced). Every hook is registered in an `ExitStack` and removed on every
  path, on the disposable model `evaluate` receives. **Hook places, exactly:**
  `model.dropout` (forward hook, residual ℓ = 0); `model.blocks[ℓ]` (forward hook, output
  `[0]`, residual ℓ + 1); `model.blocks[ℓ].attn` (forward hook, output `[0]`, attention
  output); `model.blocks[ℓ].mlp` (forward hook, MLP output); `model.blocks[ℓ].attn.proj`
  (forward **pre**-hook, input `[0]`, head slices). No hook on `tok_emb` or `pos_emb`
  (the sum is what the stream holds). `gpt.py` and `edits.py` are not changed.
- `pairs.py` (excerpt `pair_checks`): tokenise both prompts, the checks of section 3, the
  answer tokens, the margins; returns the checks with their numbers or the refusal.
- `metric.py` (excerpt `restored_share`): margin, restored share, flips, relative
  difference; pure functions on tensors, tested against hand-worked numbers.
- `job.py`: the calculation object with `prepare(manifest, tokeniser)` (limits, pair
  checks), `evaluate(model, plan, check_stop)` (clean, corrupted, then the maps in the
  order residual, attention and MLP, heads, head by position, ablations, reporting
  progress after each batch) and `finish(arms)` (the JSON reply), run through
  `checkpoint.evaluation_admission()` as `PromptWork.admission` does.
- `jobs.py`: one job at a time, modelled on `model_token_frequency_jobs.py`: a worker
  thread holding the lease, `progress(done, total, stage)`, a stop event checked before
  every batch, the deadline, an unguessable ticket, the result held for 120 s
  (`READY_TTL`, as projections) or until saved. **What a stop can and cannot do (design
  review, 28 December 2026):** a Python thread cannot be killed, so Stop and the deadline
  take effect at the next `check_stop` (before each batch, and as a pre-hook on each block
  as `_measure` does), and the slot is released only when the thread leaves `observe`,
  as `FrequencyJobs._run` does with its `lease`. A hook left behind after a failure cannot
  reach another screen, because the model it was on is the request's own and is dropped
  with the job; the `ExitStack` matters only for the job's later maps. `POST /check`
  cannot reuse `run_prompt_observation` as it is (its `Calculation` union is closed to
  three kinds); it follows the same `_Worker` pattern in the lesson's package, or widens the
  union, the builder's choice, recorded.
- `copying.py`: the generator (both forms, seeded), the written pairs, the probe.
- `records.py`: saved maps, `<data>/interventions/<32 hex>.json` written through
  `downloads/safefs.py` with a content digest, as `thinking/steps_runs.py` writes.
- `routes.py` (`APIRouter(prefix="/api/interventions")`, through `ModelStateRoute` as
  the microscope routes): `POST /check` (the pair checks, two passes, synchronous, the
  microscope's 15 s deadline); `POST /start` (202, ticket); `POST /status`; `POST /cancel`;
  `POST /save` (the ticket's result as a record); `GET /records`; `GET /records/{id}`;
  `POST /copying-dataset` (form, seed; makes the dataset); `POST /average` (50 pairs, a
  job like `/start`).
- Shared files touched: `app.py` (router, the jobs object, stopped at shutdown and on a
  data reset), `deletion_kinds.py` (kind `intervention-map`), `reset_data.py` (its
  description names it), `storage_routes.py` if Storage lists kinds explicitly,
  `source/excerpts.py` (the three excerpts), `docs/glossary.md`.

### The saved map (`version` 1)

`id`, `made_at`, `source` (run, step, revision, format, private), `architecture`,
`tokeniser` (type, sha256), `prompts` (both texts and ids, the differing positions),
`answers` (ids, pieces, how chosen), `checks` (every check with its number), `margins`
(clean, corrupted), `maps` (each: kind, rows, columns, labels, `margins` raw per cell and
`restored` per cell; raw margins are kept so a test can recompute every share),
`readings` (relative differences; probe accuracies when present, with seeds and counts),
`ablations` (per head, zero and mean margins), `conditions` (threads, load before and
after, PyTorch version, training running, seconds), `copying` (form and seed, when the run
was trained on the lesson's dataset; read from the dataset's provenance, not from the
person).

### Web (`web/src/features/interventions/`)

`InterventionScreen.tsx` (sections 1 to 9), `PairForm.tsx`, `PairChecks.tsx`,
`threeRunsFlow.ts` (the adapter to the shared `components/processFlow/`, which draws the
SVG, the text alternative and the table twin; design review, 28 December 2026), `PatchMaps.tsx`
(`Heatmap` ×4, out-of-range list, sentences), `DiffersOrMatters.tsx`, `AblationCompare.tsx`
(`SignedBars`, table), `CopyingTask.tsx`, `interventionsApi.ts`, `sentences.ts` (the rules,
pure, tested), `interventions.css` (tokens only), `interventionsFixture.json` (made by the
server code on a fixture run in a server test, with a drift test as other features do),
`interventionsEvidence.json` (phase 5). Shared: `web/src/app/nav.ts` (one item in Look
closer), the router, the controls registry (`web/src/content/controls/`: Clean,
Corrupted, Clean answer, Corrupted answer, Check the pair, Patch every place, Stop, Save
this map, Make the copying dataset, Average over 50 pairs, the layer and position
controls), `web/src/features/map/patterns.ts` (a card `activation-patching` with status
`runs`), links from the microscope prompt view, the architecture map and Explore's
Switch parts off, and `explainGuides.ts`.

### Guide

`docs/concepts/activation-patching.md` (idea, the arithmetic, see it, read it, common
misunderstandings, as `attribution-and-ablation.md`), and a short section in
`attribution-and-ablation.md` pointing to it. `docs/CURRENT-STATE.md` gains a line.

## States, keyboard and 390 px

Loading, empty (no GPT; no saved maps), and error with retry for every request. Busy (the
saved-state slot taken: "Another saved-model reading is running; trying again"). A private
run awaiting confirmation. A pair refused (section 3, the failing check named). A job
running (progress, Stop), stopped (nothing kept), failed (the reason), timed out (the limit
and the elapsed time), result expired before Save ("patch again"), lab restarted. A model
without MLPs (rows missing, said so). A saved map whose run was deleted (it opens; the run
link says it is gone). Every map and the diagram reachable by keyboard: arrow keys move
the chosen cell (the `Heatmap` already does this), Enter chooses it and the diagram
follows; the diagram's layer and position controls are ordinary selects. Live region for
progress. Maps scroll sideways inside their own frame at 390 px; the page itself does not
scroll sideways. Both themes, reduced motion (the diagram's arrow does not animate),
colour and type tokens only, flips and out-of-range cells marked by symbols as well as
colour.

## Rules that bind it

- **Connecting out.** Nothing leaves `127.0.0.1`. No screen of this lesson contacts any
  other program.
- **Source locks.** None edited; `training/worker.py` is run through Train only.
  `python scripts/relock.py --check` unchanged after each phase.
- **Fresh clone on Linux.** Every server test trains or builds its own fixture GPT on the
  CPU; nothing needs a model file; no test depends on timing beyond "finishes within the
  deadline" with the deadline raised in tests.
- **Teaching text.** British spelling, sentence case, plain words; only what was measured
  or what the code does; sentences built from values by tested rules; no outside claim
  until phase 6 quotes it; new terms in `docs/glossary.md`.
- **Ports.** End-to-end runs set `MODELLAB_E2E_PORT`, never 8321 or 8399.

## Outside claims the lesson would like (all not read)

Each is what the agent believes. None reaches a page until phase 6 reads its source in a
session the owner allows and quotes it with the date; any that cannot be sourced is dropped.

- Activation patching (also "causal tracing" and "interchange intervention") is a standard
  way to locate where a model's answer depends on an input fact; Meng and others, "Locating
  and Editing Factual Associations in GPT" (2022), applied it to GPT-2 XL and GPT-J
  **(not read)**.
- Two-layer attention-only transformers trained on text form "induction heads" that copy
  the token that followed an earlier occurrence of the current token; Elhage and others, "A
  Mathematical Framework for Transformer Circuits" (2021), and Olsson and others,
  "In-context Learning and Induction Heads" (2022) **(not read)**.
- Wang and others, "Interpretability in the Wild: a Circuit for Indirect Object
  Identification in GPT-2 small" (2022), used patching per head and the logit difference
  metric on GPT-2 small **(not read)**.
- Heimersheim and Nanda, "How to use and interpret activation patching" (2024), discuss
  the choice of metric, the corrupted prompt, and the difference between noising and
  denoising **(not read)**.
- Zhang and Nanda, "Towards Best Practices of Activation Patching in Language Models"
  (2023), compare corruptions and metrics **(not read)**.
- Probes can read a property that the model does not use (Hewitt and Liang, "Designing and
  Interpreting Probes with Control Tasks", 2019; Belinkov, "Probing Classifiers", 2021)
  **(not read)**.
- GPT-2's GELU is a tanh approximation (the GPT-2 code release) **(not read)**.

## Deliberately left out, and why

- **Steering by adding a direction.** On these models the honest version is: average the
  clean-minus-corrupted difference at one site over many written pairs, add a scaled copy
  to held-out prompts, and measure. For a single pair, adding the difference at the exact
  site is patching itself, so it teaches nothing new; for averages it needs the held-out
  protocol and a second lesson's worth of checks. Left for a later ticket (decision 6).
- **GPT-2 small.** Decision 4.
- **Patching attention patterns, queries, keys, values, paths.** Each doubles the maps and
  the explanation; the heads map plus the one-head-by-position row already shows where a
  head's effect enters.
- **Noising against denoising.** The lesson patches clean into corrupted only (denoising:
  "what is enough to bring the answer back"). The reverse direction answers "what is
  needed", which is the ablation section's question; it is named in the guide as the other
  direction and not drawn (decision 5).
- **Means over many texts for ablation.** The lab's mean ablation is per prompt; changing
  it would change Explore. The difference is stated.
- **A library** (TransformerLens and the like): ruled out by the Deeper look design.

## Risks, and what a reviewer should press on

- **The "told apart" threshold.** Too low draws noise; too high refuses honest pairs on
  weak models. Press on phase 1's calibration and on whether the page shows the margins
  so the person can judge.
- **Batched arithmetic.** Press on the tolerance: does batched patching give the same
  margins as one patched run at a time, on every preset, within the stated bound?
- **Hooks left behind.** Every path, including Stop and an exception inside a hook, must
  remove every hook: the model is disposable, but a leaked hook inside one job would
  corrupt that job's later maps. Tests count `_forward_hooks` after each map.
- **Sentences that overclaim.** Press on every template in `sentences.ts`: does its rule
  guarantee the sentence is true of the numbers it prints?
- **The fixed-length shortcut.** The worked example's model copies a fixed distance back
  (consistent with the maps; not verified). A page that called it an induction head would
  be wrong. Press on phase 4's rule.
- **The probe.** A probe reading the letter where patching restores nothing is the
  section's point; press on whether its held-out split is really held out (different
  seeds, no shared lines) and whether chance is shown.
- **Medium and the 32 MiB archive limit.** Settled (design review): the lesson passes 96
  MiB, because a finished run's last step is always a full checkpoint.
- **Whole-row reasoning.** Press on any code or sentence that adds shares, or reads a
  near-zero denominator as a finding (design review).
- **Holding the microscope's slot.** Seconds, but on a busy machine longer; press on the
  deadline and on the other views' retry.
- **A person's own model shows nothing.** That is a result; press on the page saying it
  plainly ("no single place restores more than 0.2 of the margin for this pair") rather
  than steering them away.

## Testing and acceptance

- **Server, pure** (`test_interventions_metric.py`): margins, restored share (including
  above 1 and below 0), flips, relative difference, on hand-worked tensors.
- **Server, hooks** (`test_interventions_hooks.py`, on fixture GPTs of every "break it"
  shape, trained a few steps): patching at a position before the change gives exactly the
  corrupted margin (causal models); the embeddings at the only changed position give the
  clean margin; the final residual at the last position gives the clean margin; patching
  every head of a layer at every position equals patching that layer's attention output
  at every position (exactly in one run: the projection's bias is a weight, the same in
  both runs, so there is no bias term; design review, 28 December 2026); per-head shares
  are **not** asserted to add up (a test with a fixture where they do not, so no later
  code assumes it); the reverse patch on a site before the change moves the clean margin
  by exactly 0; heads ablated through these hooks with
  zeros equal `Edits` zero ablation; batched equals one-at-a-time within the tolerance;
  no hook is left on the model after a map, a Stop or an exception.
- **Server, checks** (`test_interventions_pairs.py`): every check's pass and failure,
  with BPE, word and character tokenisers; answers that encode to several tokens refused.
- **Server, job and routes**: one job at a time; progress counts reach the total; Stop
  ends within one batch and keeps nothing; the deadline; the slot is released on every
  path; private runs refused without confirmation; save, list, read, delete (deletion
  kind), reset; the fixture written for the web, with its drift test.
- **Server, copying** (`test_interventions_copying.py`): the generator's text is the same
  for the same seed; pairs differ in exactly one letter and tokenise to the same length;
  the probe's training and test pairs share no line; a quick Tiny run on the copying text
  (a few hundred steps, seeded, fewer than 30 s on a CI runner, measured in phase 4) learns
  to copy above a stated share, or the test is marked slow with the reason.
- **Web** (Vitest): every section's states against the fixture; the sentences' rules;
  out-of-range listing; the diagram follows keyboard selection; the table twins hold every
  value.
- **End to end** (`e2e/interventions.spec.ts`): a seeded run and saved map; check a pair,
  see a refusal for a length mismatch, patch, stop, save; at 1440 and 390 px, both themes,
  by keyboard.
- **Real runs on the Mac** (phase 5): the worked example on both copying forms through
  Train, a pair on the owner's own Small run on the built-in sample, the 50-pair average
  and the probe; recorded in `interventionsEvidence.json` and the ledger with conditions.
- **Acceptance**: a second agent follows the worked example on a real save, recomputes
  every restored share from the saved raw margins, checks every sentence against its
  numbers, and records what a first-time reader would not understand.

## Phases (each one builder and one reviewer)

1. **Hooks, metric and pair checks** (server). `hooks.py`, `metric.py`, `pairs.py`, the
   calculation object through `evaluation_admission` called from a test; the exactness
   tests; the tolerance ε measured on fixture models of every preset and the test
   1.0 ≥ 1,000·ε; the reverse patch and the head output difference; **Suggest a corrupted
   prompt** as a function with its time on Small; `max_archive_bytes` at 96 MiB and the
   refusal text in `inspect/checkpoint.py` naming the limit passed (design review, 28
   December 2026). No routes, no screen.

   **As built (28 December 2026, not yet reviewed).** `server/modellab/interventions/`:
   `hooks.py` (`capture`, `patched_logits`, `Patch`; the five hook places exactly as
   above; refuses a model in training mode or one that already carries any hook; every
   hook in an `ExitStack`; a `check_stop` pre-hook on each block), `metric.py`, `pairs.py`
   (`tokenise_pair`, then `judge_pair` from the two runs' last-position scores; refusal
   texts as section 3 words them), `suggest.py`, `job.py` (`InterventionCalculation` with
   `prepare`, `evaluate`, `finish`, modes `check` and `patch`; `run` reads through
   `evaluation_admission()` with `max_archive_bytes` = `checkpoint_decode.MAX_FILE_BYTES`,
   96 MiB). `inspect/checkpoint.py` (not locked) now says "exceeds the 1 MiB prompt limit"
   with whatever limit was passed. Three excerpt titles in `source/excerpts.py`. Tests:
   `test_interventions_{metric,hooks,pairs,suggest,job}.py`. Calls the builder made:
   - **Exactness is asserted on one-row runs.** A batch of several rows can differ from
     a one-row run in the last bits: on a width-16 fixture (weights scaled by 20) a batch
     of 3 moved a margin of 7.446 by 2.9e-6. So "exactly 0 before the change", "exactly 1 at the
     embeddings and the last block", heads equal attention output, and `Edits` zero
     ablation equal to the hook's are asserted with each row in a batch of its own, on
     every break-it shape; batched rows are bounded by ε.
   - **ε measured** (largest |batched − one-at-a-time| margin over every site kind and
     layer, every row, 32 positions, random weights scaled by 5, vocabulary 65, PyTorch
     2.15.0, this Mac at load 38 to 48): Tiny 0.0, Small 0.0, Medium 0.0, with 1 thread
     and with 4. The width-16 fixture (16 positions): 1.4e-6 and 3.8e-6 on two seeds.
     So 1,000·ε ≤ 0.004 and the threshold stays 1.0. The test measures ε again on each
     run (every row on the fixture and Tiny, every 5th on Small, every 17th on Medium) and
     asserts 1.0 ≥ 1,000·ε; Linux may give other last bits, which is why it measures.
   - **The page's restored share uses one-row clean and corrupted margins** against
     batched patched margins; the difference is within ε.
   - **The reverse patch** runs one row per chosen cell, in one batch (the request may name up to two
     residual cells; otherwise `outlined_cells` picks those with relative difference at
     least 0.05 and |share| under 0.05, other positions before changed ones, largest
     difference first). `moved` = (margin(clean with the corrupted vector) − margin(clean))
     ÷ gap; `both_under` is true only when both directions are under 0.05.
   - **Suggest a corrupted prompt** tries, at each position after the first, the 20
     tokens the model scores highest *for* that position (the clean run's scores at the
     position before), skipping the token already there, so at most 31 × 20 = 620 runs at
     32 positions (position 0 has no score and is not tried). It offers the largest gap
     only if it reaches 1.0 and its text tokenises back to the same ids. (Review: the
     offer is confirmed by running the changed prompt alone, so its gap and answers are
     exactly what the checks then measure; a batched gap differed from them by up to
     4.8e-6 on the width-16 fixture. A prompt over 32 positions is not searched.) Time on Small,
     32 positions, random weights, 1 thread, load 58: 613 runs in 0.35 to 0.55 s
     (vocabulary 65), 619 runs in 0.35 to 0.49 s (vocabulary 2,048).
   - **Answers outside the vocabulary** (a character tokeniser's unknown id) are refused
     as "not in this model's vocabulary"; a prompt under 2 tokens is refused by the limit
     check. A non-finite score refuses with `intervention_nonfinite`.
   - **Limits in `prepare`:** 2,048 runs (the map, two reverse cells and two ablations per
     head) and 400,000 million multiply-adds; Medium is allowed until phase 2 measures the
     deadline. The phase 2 job reports progress through the calculation's
     `progress(done, total, stage)`.
2. **The job, routes and records** (server). `jobs.py`, `routes.py`, `records.py`, the
   deletion kind, reset, `app.py`; the deadline measured on Medium at load 30 or more
   (needs a real if busy machine, not a quiet one); the web fixture and its drift test.

   **As built (28 December 2026, not yet reviewed).** `server/modellab/interventions/`:
   `jobs.py` (`InterventionJobs`, `app.state.interventions`), `records.py`, `routes.py`
   (`/api/interventions`: `GET /overview`, `POST /check`, `POST /suggest`, `POST /start`
   (202), `POST /status`, `POST /cancel`, `POST /save`, `GET /records`, `GET
   /records/{map_id}`); the deletion kind `intervention-map` in `deletion_kinds.py`; the
   `interventions` folder in `reset_data.COLLECTIONS`, the reset's busy check and
   `revoke_all`; `interventions` in `/api/system`'s inspections; shutdown in `app.py`.
   Tests: `test_interventions_routes.py`, `test_interventions_fixture.py` (writes
   `web/src/features/interventions/interventionsFixture.json` with
   `MODELLAB_WRITE_INTERVENTIONS_FIXTURE=1`), and additions to the phase 1 tests. Calls the
   builder made:
   - **The job.** `start` takes the saved-state slot before it returns (so a second map, a
     check, or another microscope reading is refused at once: `intervention_busy` or
     `model_state_busy`, 409) and hands the lease to one worker thread, which releases it on
     leaving the reader on every path. Its ticket is 32 unguessable characters. States:
     `running`, `stopping` (Stop pressed, the thread not yet out), `ready`, `saved`,
     `stopped`, `failed`, `timed_out`. Stop and the time limit act at the next `check_stop`
     (before each batch and in each block, phase 1's hooks); a stopped, failed or timed-out
     job keeps no result and writes nothing. A finished map is held for 120 s from its end,
     or until a newer job starts; `save` writes it once (saving again returns the same
     record). A refused pair finishes `ready` with its checks and nothing to save.
   - **The time limit, measured.** The longest map the limits allow: Medium, vocabulary
     2,048, 32 positions, 1,870 runs and 399,275 million of the 400,000 million
     multiply-adds, from its 76.3 MiB full checkpoint (a one-update run, its pair let
     through the checks for the timing), the whole job five times on this Mac (12 cores,
     CPU, load average 36 to 48 from another project): with the server's default 6 threads
     18.3, 11.5, 13.4, 11.1 and 10.6 s; with 1 thread 5.1 to 5.8 s. `DEADLINE_SECONDS` = 4 ×
     18.3, rounded up to 75 s. Tested with an injected slow step and a replaced clock: the
     job ends `timed_out` with the limit and the elapsed time, no hook, the slot free.
   - **Medium and large vocabularies** (the phase 1 review). Measured sizes are under "Which
     models". The limits are not raised: both are the shared reader's (`MAX_MODEL_BYTES` in
     `inspect/checkpoint.py`, `MAX_FILE_BYTES` in `checkpoint_decode.py`), and raising them
     would let every microscope view read larger files and models than it was measured
     for; a 96 MiB read is already one whole file in memory. `start`, `check` and `suggest`
     work out the weights from the run's shape before taking the slot and refuse with
     `intervention_model_too_large` ("… a vocabulary of up to 8,055 tokens fits; this one
     has 8,192"); a file over 96 MiB is refused by the reader, whose refusal now carries the
     file's size and the limit, and the job words it as `intervention_file_too_large` (a
     full checkpoint holds the optimiser's two running averages; about how large a
     vocabulary would fit; a snapshot step holds the weights only).
   - **The reader's refusal** (`inspect/checkpoint.py`) now says "A selected saved file is
     N bytes; this reading takes files of at most L" (the limit is the caller's; it said
     "prompt limit").
   - **Unknown tokens where the prompts differ** (the phase 1 review): a caution, not a
     refusal, `unknown_token`, naming the prompt and positions: the map shows the effect of
     the unknown token there, not of the text typed. (Both prompts unknown at the same
     place was already refused by `something_changed`.)
   - **A bad `reverse_cells`**, a bad mode, or more than two cells are `LabError`s (422,
     `intervention_bad_cell`, `intervention_bad_request`) with the map's layer and position
     ranges in the words; a cell is checked in `prepare`, so through `/start` it ends the
     job as `failed` with that error.
   - **Check and suggest are synchronous** (`POST /check`, `POST /suggest`), not through
     `run_prompt_observation`: `InterventionJobs.run_now` runs the calculation in the
     request's worker thread through the same slot with the microscope's 15 s limit. Mode
     `suggest` is new in the calculation: phase 1's `suggest_corrupted` on the clean prompt
     through the reader. The check's reply adds `plan` (the runs and multiply-adds a map
     would take, and an `estimate` scaled from the last map this lab drew, or null).
   - **Saved maps**: `<data>/interventions/<32 hex>.json`, version 1, the job's reply with
     `id`, `made_at`, `private` (the run's recorded privacy, read when the job starts) and
     a content digest, written whole through `safefs` as `thinking/steps_runs.py` writes. At
     most 100 maps and 25 MiB; one map at most 256 KiB (the largest map the limits allow
     replied 88,233 bytes). A private map opens only with `confirm_private`. A link in the
     folder is never followed. The reply also names `architecture` and `tokeniser` (type,
     sha256) for the record.
   - **A restart** loses the job (it is in memory only): the status poll gets 404
     `intervention_job_not_found`, whose words say no job survives a restart; a saved map
     survives. The lab's shutdown stops a running map and waits for its thread.
   - **Not done here:** the Storage page's row (`web/src/features/storage/SavedRecords.tsx`)
     waits for phase 3: its "Made on" link would lead to `/intervene`, which does not exist
     until the screen does; the deletion kind's catalogue it reads is built and tested.
     No `/copying-dataset` or `/average` (phase 4).

   **Review of phase 2 (28 December 2026, a second agent).** Fixed in the branch: `start`
   read whether a run was training after taking the saved-state slot, outside any `try`, so
   a raise there held the slot for the life of the lab (it is read before the slot now,
   null when unreadable, and every step between the slot and the thread releases it); the
   worker ends its job in a `finally`; two saves at once wrote two records (one at a time
   now); a timed-out map records the load average and cores in its status and words
   (`load_at_end`, `cores`; above one task per core the hint says to patch again when the
   computer is less busy first); a run deleted while its map runs is not refused (the
   map holds the weights in memory, as every microscope view does) but the reader's
   recheck fails the job, keeping nothing, worded "The saved step changed or was deleted
   while it was being read"; the status names the stage being worked on before its first
   batch ends. The tests trained 240 updates in each of three modules (34 s at load 60 to
   65, past the runs tests' 30 s wait); one 40-update run at a learning rate of 0.03
   (`conftest.intervention_files`, gap about 19, 8 to 11 s) is trained once per test
   process with a 120 s wait. The reverse-patch test's exact 0 on a batch of two rows is
   now the 1e-5 bound above (1.0e-7 measured on those weights). The job does not change
   PyTorch's thread count: it uses the process's (`MODELLAB_THREADS`, half the cores),
   which `torch.set_num_threads` would change for the whole server.
3. **The screen** (web). Sections 1 to 7 and 9 against the fixture: the pair form and
   checks, the flow diagram (the `threeRunsFlow.ts` adapter on `processFlow`), the
   four maps (with `Heatmap`'s new `marks` prop), the readings, the ablation comparison,
   save;
   nav, controls registry, glossary entries, links from the microscope and Explore,
   `e2e/interventions.spec.ts`.

   **As built (28 December 2026, not yet reviewed).** `web/src/features/interventions/`:
   `interventionsApi.ts` (the requests, `useMapJob`: start, poll every 400 ms, stop, save;
   a 404 `intervention_job_not_found` clears the job and shows the server's words),
   `sentences.ts` (every rule that turns numbers into a sentence, tested on the fixture),
   `threeRunsFlow.ts` (the three lanes on `processFlow`; heads only in the attention box's
   detail and the patched box's tags), `PairChecks.tsx`, `RunsFlow.tsx`, `PatchMaps.tsx`,
   `DiffersOrMatters.tsx`, `AblationCompare.tsx`, `InterventionScreen.tsx` at
   `/intervene` ("Swap one activation", under Look closer). Shared: `Heatmap`'s `marks`
   prop (a symbol per cell, drawn and said in the readout); `TokenStrip`'s `changed` mark
   (a double outline and the word). The fixture gained a failed and a timed-out job, made
   through the server's routes. Calls the builder made:
   - **Sections are numbered 1 to 8**: Read it is 8 for now; phase 4 inserts the copying
     task before it and renumbers.
   - **Colour and marks follow the printed value.** A map is coloured by its shares rounded
     to three decimals, so a share that prints 0.000 (a float's rounding error at positions
     before the change) is neutral, not the faintest red; ▲ and ▼ mark a printed share above
     1 or below −1; ✓ marks a patched run whose top token is the clean answer.
   - **"Needed"** in section 7 means the mean ablation takes away at least half of a
     positive clean margin. "Half the gap" was tried first and refused the design's own
     example (8.92 to 2.85).
   - **The cell the runs follow** defaults to the residual stream after the embeddings at
     the first changed position; choosing a cell in any map, by click or Enter, moves it.
   - **The 120 s hold** is said in words with the clock time it ends; Save after it gets the
     server's not-kept words. A busy slot (`model_state_busy`) is explained as another
     reading, naming a patching map, here and in the Model microscope's busy note.
   - **Storage** lists saved maps (`intervention-map`) with the link to `/intervene`.
     Links lead here from the microscope's prompt readout and from Explore's Switch parts
     off, carrying the run, step and text.
   - **Tests**: `InterventionScreen.test.tsx` (12, on the fixture: loading, empty, error,
     refused, running, ready, saved, stopped, restart, failed, timed out, busy, saved and
     private maps, keyboard choice of a cell); `e2e/interventions.spec.ts` on a run trained
     in the test as `conftest.INTERVENTION_CONFIG` is (about 30 s), at 1440 and 390 px in
     both themes, with wider text and at twice the text size; the timed-out state there is
     the fixture's reply.
   - **Not done here:** "Reproduce this" for a patch (it needs a new server snippet); the
     probe's maps (phase 4). (`/intervene` was added to the content-security-policy
     spec's screens in the review.)

   **Review of phase 3 (28 December 2026, a second agent).** Every state was captured at
   1440 and 390 px in both themes and at twice the text size and read; no page scroll in any.
   Fixed in the branch: a mark could disagree with its printed number at a rounding tie (the
   marks rounded with `Math.round`, the numbers with `toFixed`: 1.0005 printed 1.000 but was
   marked ▲, −0.0005 printed −0.001 but was not counted below 0); the legend now says what
   0, 1 and below 0 mean; the table twins carry ▲ and ▼ as well as ✓, and a test reads every
   cell of every map by keyboard against its twin; the overview's "a map is running" stayed
   after the map ended (it is read again when a job ends); focus went to the page after Stop
   and Save (it goes to the line that says what happened); the hold now says that leaving or
   reloading the page loses the map (the ticket lives in the page only); the maps say they are
   for one pair on one saved step; the needed sentence says "block", as the tables do, and its
   rule ("taking away at least half of it"); "1 save"; an unmeasured claim that most
   hand-written pairs fail on a prose model was removed. **"Needed", worked:** the design's
   example (clean 8.923, corrupted −8.872, mean ablation 2.852) takes away 6.07 of 8.92, at
   least half, so needed; "half the gap" (8.90) would refuse it. A clean margin of 2.0 falling
   to 1.2 is not needed (0.8 < 1.0); a margin of 0.5 falling to 0.2 is (0.3 ≥ 0.25), though
   that is only 0.3 of a logit, which is why the sentence prints both margins. The clean margin
   of a usable pair is always positive (its clean answer is the top token), so the rule always
   applies. Kept as the builder set it.
4. **The copying task** (server and web). `copying.py`, `/copying-dataset`, `/average`,
   the probe and its time, section 8; the character tokeniser and the Train link with
   seed; pairs with distinct first-half letters; the rules for any sentence naming a
   mechanism, checked against attention patterns read through the microscope's own
   reader; the slow-test decision. Needs real training runs through Train: both forms,
   seeds 0, 1 and 2 (six runs; the probes took about 2.5 to 4 minutes for 2,000 Tiny
   updates at load averages of 33 to 69, outside Train, so about 25 to 60 minutes in all,
   to be measured through Train). A quiet machine is not needed: load changes the
   time, not the weights; the thread count can change the last digits and is recorded.

   **As built (28 December 2026, not yet reviewed).** `server/modellab/interventions/
   copying.py`: the text (20,000 lines, `random.Random("copying-{form}-{seed}")`, distinct
   letters per line), its title, the written pairs (8 letters, bar, 3 copied; letter 4
   changed), the probe's splits (check pair seed 0, averaged pairs seed 1 × 50, probe
   training seed 2 × 1,500, test seed 3 × 400; no prompt shared), `make_dataset` (reuses a
   ready dataset with the same title and text hash), and `provenance`: a run counts as a
   copying run only when its record's dataset name parses as a copying title **and** the
   sha256 of the regenerated training split equals the run's recorded `text_sha256.train`
   (a dataset merely named alike is refused; tested). The probe (excerpt `linear_probe`)
   is multinomial logistic regression on standardised vectors, all sites batched in one
   `bmm`, 300 Adam steps at 0.05, seed 0, stop checked every 25 steps; the control is the
   same probe on shuffled training labels. `hooks.residual_rows` reads the residual stream
   for many prompts. Routes: `POST /copying-dataset`, `GET /copying?run_id=`, `POST
   /average` (mode `average`: each written pair's residual and heads maps, refused pairs
   counted and listed, mean and 10th/90th percentile only from 10 usable pairs, then the
   probe; nothing to save). **The average has its own limit, 240 s:** measured 16.0 to 26.6 s
   on four real runs at load 46 to 49 and up to 58 s inside the test suite at load 40 to 53,
   so 4 × 58 ≈ 232, rounded up. The map's 75 s is unchanged. Snippet `patch` (Reproduce this
   for the chosen cell): `test_interventions_reproduce.py` runs it for a cell of every map
   kind and checks the saved margins and share to 1e-5.

   **Slow-test decision.** Measured through Train: 32-wide runs of 200 to 1,200 updates never
   learned to copy (at most 5 of 100 clean answers right, none usable), so the default tests
   use a 20-update run for every path (refused pairs, no average drawn, probe shape, stop,
   time limit, shutdown, **shutdown while the saved model is still being built**, which is
   now tested for both modes), and the run that learns (Tiny with Train's defaults, 2,000
   updates, seed 0, about 2.5 to 8 minutes) is `-m slow`, as is the writer of
   `copyingTrainedFixture.json`.

   **The six runs (Tiny, Train's defaults, through Train, 28 December 2026, load 22 to 54).**
   Fixed form, 2,000 updates: seed 0 learned to copy (validation loss 1.759; 50 of 50
   written pairs usable; residual mean 1.000 at the changed letter after the embeddings and at
   the last position after blocks 0 and 1, 0.000 elsewhere; heads mean block 0 head 1 1.000,
   block 1 head 1 0.054; probe 1.000 at the changed position at every layer and at the last
   position after blocks 0 and 1, 0.10 to 0.14 at positions 4 to 7, control at most 0.053;
   mean-ablating block 0 head 0 takes the clean margin from 16.59 to −0.54 while patching it
   restores 0.000). A second seed-0 run in the slow test gave the same pattern. **Seeds 1 and 2
   did not learn** (validation loss 2.936 and 2.935, gap on the check pair under 0.0001, 0 of
   50 usable). Varying form, 6,000 updates: seed 0 reached validation loss 1.996 but got the
   written pairs wrong (0 of 50 usable); seeds 1 and 2 had not finished training when this
   was written. So the suggested updates learn the task for one seed in four measured: the
   page says only what each run shows (no average is drawn below 10 usable pairs), but the
   suggestion needs the owner's call (below).

   **Mechanism names stay off the page.** Attention at the last position of the 50 pairs,
   seed 0 fixed: block 0 head 1 puts 0.86 on the changed letter (8 positions back), block 0
   head 0 0.93 on the bar. That fits a head looking back a fixed distance, but on one seed of
   three, so no sentence names it; decision 10 still waits for phase 6's sources.
   Web: `CopyingTask.tsx` is section 8 and Read it is now 9 (with the `linear_probe`
   excerpt); sentences in `copyingWords.ts` (tested); controls `interventions.copying.*`;
   glossary entries Copying task and Linear probe. Not done in phase 4: section 6's third
   probe map (the probe is shown in section 8 only).

   **Review of phase 4 (28 December 2026, a second agent): the worked example, measured.**
   Every run below was trained through Train (`POST /api/runs` on a scratch data folder, the
   lab's own training path), Tiny preset (2 layers, 2 heads, 64 wide, context 64), vocabulary 29
   (the character tokeniser `POST /copying-dataset` fits), batch 32, warm-up 50, CPU, 6 threads,
   one run at a time on this Mac (12 cores) while other agents used it; then `POST /average`
   counted the usable written pairs. The criterion, written before the first run: a run has
   learnt the task when at least 45 of the 50 averaged pairs pass the checks; a setting is
   suggested only if seeds 0 to 4 all learn, each within 15 minutes of training. Training is
   deterministic here: a setting run twice gave the same validation loss to every printed digit.
   - **Train's defaults, 2,000 updates, learning rate 0.003** (what the link filled in): with the
     text seed 0 and run seeds 0 to 4, seeds 0 and 1 learnt (validation loss 1.759, 1.758; 50 of
     50 usable) and seeds 2, 3 and 4 did not (3.001, 2.935, 2.935; 0 of 50). As the link fills it
     (text seed = run seed, Train's evaluation every 50 updates), seeds 0 and 3 learnt (1.759,
     1.666) and seeds 1, 2 and 4 did not (2.936, 2.935, 2.938). So 3 of 9 different runs; a run
     that does not learn never leaves its plateau near 2.94 (one 3.00), where a run that learns
     leaves it by update 250. The builder's seeds 1 and 2 are reproduced exactly. Training
     0.8 to 7.4 minutes, load averages 15 to 37.
   - **Learning rate 0.001**, the one change: text seed 0, run seeds 0 to 4, all learnt (1.676,
     1.714, 1.672, 1.741, 1.673; 50 of 50 each); as the link fills it, seeds 0, 1, 3 and 4 learnt
     and **seed 2 reached 1.736 yet passed 0 of 50** (47 failed "gets the clean prompt right", all
     50 "told apart", gaps under 0.05). The cause: every line of the text follows a newline and
     the written prompts did not start with one. On that run, the clean answer was the top token
     after 3 of 50 written prompts as written and after 50 of 50 with a newline in front. **Fixed
     here**: a written pair is a newline, 8 letters, the bar and 3 letters (13 tokens; the changed
     letter is at position 4; the first column is labelled "line start"). With the fixed pairs,
     seeds 0 to 4 as the link fills them all learnt: 50 of 50 usable each, validation loss 1.676,
     1.681, 1.736, 1.721, 1.673, training 1.2 to 6.2 minutes at load 17 to 33 (the same runs took
     1.7 to 13.3 minutes at load 13 to 45 the first time), the average 6.5 to 70.5 s (inside its
     240 s limit). That meets the criterion, so **the link now fills in 2,000 updates at a
     learning rate of 0.001** (`copying.SUGGESTED`), and the page prints the lab's own counts
     (`copying.TRIES`: 5 of 5 at 0.001; 3 of 9 at 0.003, whose failures copy nothing, newline or
     not; the link's five runs at 0.003 were measured again with the fixed pairs: the same 2 of 5
     learnt, 50 of 50 each, and the other 3 passed none). The trained fixture and the slow test are remade with the suggestion: same pattern as
     the worked example, now at position 4 (residual mean 1.000 at the changed letter after the
     embeddings and at the last position after blocks 0 and 1; block 0 head 1 1.003; probe 1.000
     at the changed letter, 0.89 at letter 5 after block 0 where copying restores 0.000; control
     at most 0.058).
   - **Not run**: more updates, a longer warm-up and a learning rate of 0.01 were queued as the
     next single changes and stopped once 0.001 met the criterion (one 4,000-update run was
     stopped part way and recorded nothing).
   - **A run that has not learnt**: the average still refuses to draw a mean under 10 usable
     pairs and lists each refused pair with the checks it failed (now in section 3's names, with
     its gap); the page now also says the saved step has not learnt to copy, how it was trained
     against the suggestion (from the run's own record: `trained_with`), that such runs kept a
     validation loss near 2.94, that its maps show nothing about how the task is done, and why
     the probe still names the letter at its own position.
   - **The varying form, measured the same way** with the fixed pairs: 6,000 updates at 0.001,
     seeds 0 to 4 (text seed = run seed), all learnt: 50 of 50 usable each, validation loss
     1.924, 1.865, 1.905, 1.879, 1.834, training 2.0 to 3.5 minutes at load 4 to 13 (a quiet
     spell), the average about 4 s. So the link fills in 6,000 updates at 0.001 for it, and the
     page prints 5 of 5. It was not tried at 0.003 with the pairs as they are now; the builder's
     one varying run (6,000 updates at 0.003, seed 0) passed 0 of 50 with the old pairs, which
     lacked the newline, so it says nothing either way. Its averaged maps and probe were not read
     in this review (only the usable count), so nothing on the page describes them.
   - Also fixed: a probe scored on its own training pairs passed every test (a test now checks
     which rows each split reads, and a hand-worked accuracy); the seed's help said "no seed is
     better than another", untrue of training outcomes here.
5. **Real runs and the guide** (docs and evidence). The runs listed under "Real runs",
   `interventionsEvidence.json`, `docs/concepts/activation-patching.md`, the section in
   `attribution-and-ablation.md`, `docs/CURRENT-STATE.md`, Map card; the acceptance
   review. Needs real model runs; the evidence is recorded with the load average, and on a
   quiet machine if the owner can give one.
6. **Sources** (docs). The outside claims read in a session the owner allows and quoted
   with dates, or dropped; the mechanism names kept or removed accordingly.

   **Not done (28 December 2026), and it cannot be done without connecting out.** No outside
   source has been read, so none is quoted: the page, the guide, the Map card and the
   engineering-patterns entry cite no paper and name no mechanism (no "circuit", "induction
   head", "previous-token head" or "causal tracing"; `test_activation_patching_guide.py` and
   `RecordedRuns.test.tsx` reject them). The lesson
   stands on the lab's own measurements alone. What phase 6 would add, in a session the
   owner allows: each claim under "Outside claims" read and quoted with its date, or dropped;
   the names' origin, so that decision 10's mechanism names could appear where phase 4's rule
   holds on the measured attention patterns (they do not now, on one seed of three); the
   noising and denoising terms for the two directions of patching; Hewitt and Liang's control
   tasks beside the lab's shuffled-label control; and GPT-2's GELU, which bears on decision 4.
   Without it, the ticket can be judged on phases 1 to 5.

   **As built, phase 6 (29 December 2026, the owner allowed reading public pages that day; not
   yet reviewed by a second agent).** Eight papers' arXiv pages (and the HTML of the parts
   named) were read, only for the public topic; each is in
   `web/src/features/interventions/outsideSources.json` with its authors, title, year, where
   published, the part read and the date, what it says in plain words and which of six claims
   it is cited for. Section 9 shows them (`OutsideSources.tsx`, "Where the method comes
   from"); the guide lists them in a section of the same name, rebuilt whole from the file by
   `test_activation_patching_guide.py`, which also requires every author and year its prose
   names to be a listed source. Read: Vig and others 2020 (causal mediation analysis, the
   origin); Geiger and others 2021 ("interchange interventions"); Meng and others 2022
   (causal tracing, section 2.1: clean, corrupted with noise on the subject's embeddings, and
   restored runs); Zhang and Nanda 2023 (noise against replaced tokens of the same length; the
   choice changes where effects are found; against probability, for the logit difference);
   Heimersheim and Nanda 2024 (denoising shows sufficient, noising necessary; one at a time
   each misses parts the other finds; "always based on prompt distributions"; mean ablation
   over a dataset against zeros); Wang and others 2022 (logit difference on GPT-2 small, mean
   over a reference set rather than zeros, scaling left as a future challenge); Hewitt and
   Liang 2019 (control tasks, selectivity); Belinkov 2021 (a probe shows correlation, not use).
   Sentences changed because of a source: the guide's opening no longer says patching *is* two
   prompts (Meng and others corrupt with noise; it now says "in the form this lab uses"); the
   probe paragraph says the lab's shuffled-label control is not Hewitt and Liang's control
   task; the mean-ablation paragraph says the studies' mean is over other prompts, not one
   prompt's positions. Not cited: Elhage and others 2021 and Olsson and others 2022 were not
   read, so decision 10 stays at (a): no mechanism names (the rule does not hold on one seed of
   three either). The lesson's "another size may give other maps" stays the lab's own
   statement: Wang and others only say scaling is a future challenge. GPT-2's GELU: the
   authors' `src/model.py` (github.com/openai/gpt-2, read 29 December 2026) defines it with
   `tf.tanh`, the tanh approximation, while `gpt.py` calls `F.gelu` with its default (exact),
   which settles decision 4's "(not verified)".

**As built, phase 5 (28 December 2026, not yet reviewed by a second agent):**

- *Section 6's third map.* A map (Patch every place) on a run whose record says it trained on
  the copying text, of a pair with the written pairs' shape (`copying.written_shape`), trains
  the probe and its control after the patched runs (stage `probe`, 600 steps) and returns it
  in `readings.probe`; otherwise `readings.probe_reason` says why not (`not_copying`,
  `tokeniser`, `other_shape`) and the page says it. The probe's work counts against the map's
  size limit; such a map gets the average's 240 s limit, any other keeps 75 s, and the next
  estimate leaves the probe's seconds out. The check's plan says whether a probe will run.
  On the trained fixture (fixed form, seed 0) the probe took 8.4 of 8.4 s at load 58.
- *Recorded runs.* `server/tests/test_interventions_evidence.py` (`-m slow`, written with
  `MODELLAB_WRITE_INTERVENTIONS_EVIDENCE=1`) trains through Train in a scratch lab on the
  processor: both forms, seeds 0 to 2, the suggestion; each averaged, probed and its check pair
  mapped; and a Small run on the built-in sample (Train's defaults, character tokeniser),
  three hand-written pairs checked and searched, the first offer mapped. With the trained-fixture writer it took 23 minutes at
  loads 13 to 54. The Small run is the lab's own, not one of the owner's: the owner's `data/`
  was out of bounds.
- *What the runs showed.* Varying form, all three seeds: the one position restoring 0.5 or more
  moves from 4 to 12 inside block 1; block 1 head 1 restores about 1.0 on average. Fixed form
  differs by seed: seed 0 moves inside block 0 (block 0 head 1, 1.003); seeds 1 and 2 restore
  at no single position after block 0 (largest 0.243 and 0.289, over letter 8 to copy 2) and
  their largest head is block 1 head 1. The probe read the changed letter at its own position at
  every site in every run; control at most 0.058. On the Small run none of the three
  hand-written pairs passed (one led to the same answer, two had gaps 0.877 and 0.837); every
  offer changed the last token, so its map restores 1.000 only there, by construction. The
  page and the guide say each of these, built from the record by the same rules.
- *Section 9* shows these runs as tables and sentences (`RecordedRuns`, `recordedEvidence.ts`),
  labelled as other models; one run is one run. The guide `docs/concepts/activation-patching.md`
  leads with them; `server/tests/test_activation_patching_guide.py` rebuilds its sentences and
  table rows from the record and allows only numbers the record or the code holds. Catalogue
  row 32, the Map card, the section in `attribution-and-ablation.md`, README and current-state
  lines, and a link from the microscope's architecture layers to this page are in.
- *Corrections.* The evidence test first expected every fixed seed to look like seed 0; the
  record showed otherwise and the test now names each seed's grid. The adapter is
  `recordedEvidence.ts`, not `recordedRuns.ts`: beside `RecordedRuns.tsx` the import resolved
  to the wrong file on the Mac's case-insensitive disk.
- *Not done.* Phase 6 (no outside source read: nothing may connect out); the acceptance review
  by a second agent; a quiet-machine rerun of the evidence.

**Review of phase 5 (28 December 2026, a second agent).** Every number on section 9 and in the
guide was worked out again from `interventionsEvidence.json` by the reviewer's own script and
agrees; the sentences say where copying worked for these six Tiny runs on these written pairs,
not how a model copies. Fixed in the branch:
- *The limit followed the pair's text, not the plan.* A written-shape pair on a copying run
  whose tokeniser does not read one letter a token drew no probe but took 240 s. The plan now
  sets the job's limit once `prepare` has read the tokeniser (`InterventionCalculation(planned=)`,
  `InterventionJobs._planned`); still reported from the stored `limit`. New tests stop a map,
  time it out (past 75 s it carries on, past 240 s it stops, saying 240) and shut the lab down
  with the probe running; each fails with a planted leaked slot or a stuck busy flag. (A slot
  merely not released by `with lease` is released anyway when the generator is collected, so
  the plant keeps a reference.)
- *Times without their load.* The page's and the guide's training minutes are gone (the record
  keeps them beside their loads); the guide test allows no figure taken from a time.
- *Said now:* the size (Tiny, 2 layers, 2 heads, 64 wide) and "six runs of one task at one size";
  the probe on the page as well as in the guide, with chance (1 in 26, 0.038), its control and
  that reading is not use. The guide test compares whole table rows, the Tiny and Small lines
  and the chance; three planted figures (0.996, 0.058, 1.984) and the width each fail it.
- *The Small run.* The search's three offers were all last-token changes, whose map restores
  1.000 at the last position by construction. The page keeps that map, saying it shows nothing
  about how the model answers and is there because it is what the search offered. The builder's
  question (is there a prose pair that passes every check?) was answered: on the same run,
  retrained (validation loss 1.9841141819953918, identical), every one-character change of the
  three clean prompts at every position but the last, over 56 characters, gave 593 of 3,960
  passing every check (153, 214 and 226; e.g. "the kettle pull", gap 4.08, and "Being ready is
  not the game as", gap 1.12). The writer now checks every one-letter change (lower case) at least
  3 positions before the last, 101 of 1,325 passing, and maps the largest gap, "the kettle qull"
  (position 11, gap 6.422): copying restores 1.000 at position 11 after the embeddings and 0.904
  to 1.010 at position 14 after each block. The record was remade by its writer (33 minutes at
  load 18 to 35); every earlier entry is the same but for its times and loads.
- *Not fixed, outside this phase:* at twice the text size at 390 px a `Heatmap`'s row labels
  overlap each other beside its few-pixel rows (the shared component's labels scale, its rows do
  not); the readout and the table twin hold every value. The same in sections 5 to 8.

Order: 1, 2, then 3 and 4 in either order (3 needs only 2's fixture), then 5, then 6.
Phase 6 can be skipped and the lesson stands on measurements alone. **Outside order
(design review, 28 December 2026):** phase 3 needs the flow design's phase 1 (the
component) merged, and its lanes (the flow design's phase 4). If lanes are not merged when
phase 3 starts, phase 3 builds the lane part of `processFlow/` to the flow design's types,
reviewed against that design, rather than a drawing of its own; or phase 3 ships with the
diagram's table twin only and the drawing follows. It never writes `ThreeRuns.tsx`.

## Decisions taken, for the owner to overrule

1. **Where it runs.** (a) Explore's shared adapter model; (b) the microscope's exact
   saved-state path in a worker thread; (c) a child process per map. **Taken: (b).**
   Hooks touch only a model built for this request; the person gets exact revisions and
   private-run confirmation for free; a map takes seconds, less than a child's start.
2. **Where it lives.** (a) A microscope view; (b) an Explore panel; (c) its own screen,
   `/intervene`, "Swap one activation", in Look closer. **Taken: (c)**, linked from both.
3. **The synthetic task.** (a) None; (b) a lesson-local trainer as Worked steps; (c) a
   dataset the lab writes, trained through Train. **Taken: (c)**, in two forms (fixed and
   varying length), Tiny preset, 2,000 and 6,000 steps suggested, because the model then opens in
   every other screen, and the fixed form's shortcut is itself a finding worth seeing.
4. **GPT-2 small.** (a) Not in this ticket; (b) a later, unlocked child in the
   standard-tools environment using GPT-2 files the operator already configured (no
   download), after the owner activates the GPT-2 product; (c) GPT-2's weights in the
   lab's `GPT` class. **Taken: (a), with (b) proposed as a follow-up ticket.** (c) would not
   be GPT-2's forward pass. If no GPT-2 files are on the machine, (b) needs a download of
   about 500 MB (not verified), which is the owner's to allow.
5. **Direction of patching.** (a) Clean into corrupted only (denoising); (b) both.
   **Taken: (a)**; the ablation section covers "what is needed".
6. **Steering.** (a) Left out; (b) a seventh section on the copying task with a held-out
   protocol. **Taken: (a)**, a later ticket if the owner wants it.
7. **Limits.** 32 positions, 2,048 patched runs, 400,000 million multiply-adds, 60 s,
   threshold 1.0 on the margin gap, "differs" 0.05 and "matters" 0.5, more than 3 changed
   tokens a caution: **taken as starting values**, each re-set from phase 1 and 2
   measurements and recorded.
8. **Saving.** (a) Every finished map saved; (b) saved on **Save this map**. **Taken:
   (b)**, as the microscope's readings are temporary; Storage lists and deletes saved maps.
9. **Answers chosen by the model by default.** **Taken: yes**, labelled "chosen by the
   model", because a person's guess of a single token is often several tokens under BPE.
10. **Mechanism names on the page.** (a) Never; (b) only when phase 4's rule holds and
    phase 6 has quoted the source. **Taken: (b)**, else (a).
11. **The reverse patch on two cells (design review, 28 December 2026).** (a) Clean into
    corrupted only, and section 6 says only "copying it alone brings none of the answer
    back"; (b) also the reverse direction for the at most two outlined cells, so the page
    may say "the answer does not depend on that vector" when both directions are under
    0.05. **Taken: (b)**: four extra runs make the lesson's central sentence true, and
    decision 5 still holds for the maps.
12. **Suggest a corrupted prompt (design review).** (a) Refusal only; (b) the bounded
    one-token search of section 3, on any model. **Taken: (b)**. Without it, a person on a
    prose-trained model may see only refusals and never reach a map of their own model.
13. **Placement (design review).** `/intervene` in Look closer sits beside the Model
    microscope, reads the same saves through the same slot, and is linked from it and
    from Explore, so on its own terms it is right. The sibling designs differ: inference
    internals proposes a new "Going deeper" group for all `lab-asr` lessons, while
    evaluation, agent safety and distillation join their own subjects. **Recommendation:**
    keep Look closer; if the coordinator of `lab-asr` makes a "Going deeper" group, this
    lesson is the one whose subject is already a Look closer subject, and moving it would
    split it from the microscope. The owner's call.

## What could not be established

- Every outside claim above: no page was opened.
- What a pair on the owner's own Small or Medium run on the built-in sample shows: no
  trained run was available to this agent (the owner's `data/` was not touched).
- (Settled in the design review: `_observe_eval` reads a Medium full checkpoint when its
  caller passes a limit above the file's size; see "Which models".)
- The tolerance between batched and one-at-a-time patching on Medium.
- Whether GPT-2 files exist anywhere on this Mac outside `~/.cache/huggingface`.
- How long a Medium map takes on a quiet machine (only a busy one was measured, with
  random weights).
- Whether the fixed-length model's layer 0 head 1 attends a fixed distance back, and
  whether the varying-length model's heads attend as the induction-head papers describe
  (no attention pattern was read in the probes).
- Whether the probes' results hold for other seeds and thread counts (one seed each).
