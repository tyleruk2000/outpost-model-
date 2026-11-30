# Learn what each playground does and run it yourself

This design implements [the playground reproduction audit](../handoff/2026-11-30-embedding-lab/playground-reproduction-audit.md)
(`lab-tu7`) within [the connected learning journey](../plans/2026-11-30-connected-learning-journey.md).
It covers the existing playgrounds and uses the reviewed milestones for
features still in development. The [implementation plan](../plans/2026-11-30-playground-reproduction.md)
sets out four independently verifiable batches.

## What the learner can do

A person opening a playground for the first time sees the purpose, what they
need, a labelled diagram of the operation and the first useful action. They
can change one input, predict the effect and interpret the real output. A
deeper disclosure shows the calculation and connects it to a specific task in
a real application. An optional terminal exercise tells them how to make the
same observation themselves, including which evidence would change if they
ran it on their own inputs.

Use a desktop layout where the first control and the relevant diagram or
first result are visible together. Preserve helpful existing visuals.
At narrow sizes the words, control and result follow a meaningful order.
Selected source text, query positions or saved steps drive the adjacent visual
when the playground supports that interaction. Diagrams have a text equivalent
and use labels alongside colour. Show unavailable or incomplete results beside
the stage that needs them. Do not fill a chart with invented measurements.

A matched demonstration names the actual inputs and outputs. For example,
Train shows how one fixed dataset and tokeniser produce three saved states and
what a fair comparison requires. Chat shows how the recorded input changes
between draws and why a reply can diverge from a different draw. A data utility
can teach a read-only command and use a diagram to show where it sits in the
workflow. Error, access and empty screens point to recovery or a practice entry.

## Forms of teaching evidence

| What is shown | What the interface says or offers |
| --- | --- |
| A marked implementation excerpt | Read this part of Model lab’s source. Identify its file and line, trigger, input and result. Link to a real exercise at the relevant destination when there is one. |
| A full repository file | Read the file from this checkout. A command belongs to the guide for a runnable entry point. Modules, configuration and data files can have a caller or reader. A source viewer does not guess the invocation. |
| A generated Python programme for the current selection | The complete programme, an exact save and run sequence, required artefacts, what to read in the output and a recovery path. This first batch keeps the existing disclosure button and places **Run this yourself** at the top of its expanded panel. |
| A checked-in example or a complete shell/HTTP recipe | The application and runtime, starting folder, explicit dependencies, filenames, literal commands, inputs and IDs, outputs and interpretation, cleanup and recovery. Link from the matching screen and Guide. Indicate whether it uses the learner’s selection or an authored practice fixture. |
| Illustrative arithmetic, an input block or recorded output | Name its role immediately. Input blocks name the request or file that consumes them. Recorded output names its run or fixture. Reading an illustration can lead to a separate measured exercise. |

## First release increment

Keep the current lazy disclosure, request identity, empty/loading/error states,
retry behaviour and syntax highlighting. The learner starts in a Terminal on
the machine with the selected run's data. From the root of the matching
checkout they enter `cd ./server`. Someone who knows the full path can enter
`IFS= read -r modellab_checkout` in the Terminal, press Enter, then type or
paste the absolute checkout path as the next line without surrounding quotes.
They then enter `cd "$modellab_checkout/server"`. This accepts spaces and
apostrophes in the path. From the server folder a first-time dependency setup
uses `uv sync --locked`; the install step can obtain the Python interpreter
and packages. The server uses supported Python 3.13+ and includes PyTorch.

Offer the following setup in the Terminal, using `tokens.py` here as the
example of the generated filename.

```sh
modellab_practice="$(mktemp -d "${TMPDIR:-/tmp}/modellab-reproduce.XXXXXX")" &&
  printf '%s\n' "$modellab_practice/tokens.py"
```

Under **In your editor**, instruct the learner to copy the complete Python
programme, paste it in a plain-text editor, and save it at the exact path
printed by Terminal. The filename ends in `.py`. The editor and Terminal
are distinct places. In the same Terminal, still in the server folder, run:

```sh
uv run --offline --no-sync python "$modellab_practice/tokens.py"
```

Generate the actual filename in the setup and run instructions from the
selected known template name. Shell blocks never embed the machine's own
absolute path or any user input. Read the terminal output against the
current selection and the programme's existing explanation. Re-select or
re-open the correct run if a saved step has moved or is missing. Restore or
reconnect archived data using the app where the calculation needs it.
Afterwards the printed temporary folder can be moved to the Trash.

The script imports the installed lab, opens the absolute data path in the
programme and runs in a new Python process. It can read a compatible local
run, step and matching tokeniser without a listening lab server. A client
browsing another machine's lab may lack those files or locations. Loss and
One step may also need original split text or encoded shards and may rebuild
a missing local encoded cache. Existing one-step/sampling limits and
checkpoint support continue to govern the results. Mark CPU recomputations,
in-memory practice updates and saved records according to their actual role.
The first release does not move data, auto-run a programme, or add a general
recipe component.

A generated file has a one-line Python comment applying the saved-file
workflow even outside the browser. The existing API returns `name`, `code`
and `expects`. The frontend and backend wire types stay as they are.
Guide Source uses its existing exact file allowlist. No new dynamic path
lookup is needed.

## Later release increments

1. GPT foundations follow authored data through dataset creation and ZIP,
   exact tokeniser lesson and saved ID, ordinary settings and a real short
   CPU run, then show comparison results from saved steps 0, 12 and 24.
   Provide a disposable loopback workflow. Verify the local endpoint reports
   the selected practice data directory before submitting any work. Reuse the
   standalone examples for learning individual operations. A saved
   tokeniser's exact original fitting input remains a separate provenance
   change where the historical record lacks it.
2. Inference and numerical inspection connect every generated programme to
   its displayed inputs and output fields. Add a terminal session that
   repeats the actual two Chat requests, reads the first recorded choices,
   checks shared model identity and retained context, and reconstructs
   one selected token only with matching evidence. Teach Settings' local
   chat API in the same private lab with its own request format.
3. Retrieval and supporting pages expose the existing N-gram, corpus
   preparation, scratch encoder and Recorder workflows at their visual
   entry points. Downloads/storage use small local fixtures or read-only
   probes. Map, Resources, Learning path and Guides link into the relevant
   exercises and distinguish source/configuration/input from runnable
   commands. MiniLM, RAG, comparison and tuning follow their separately
   reviewed milestones. Use clear missing prerequisites until a measured
   command works with the required assets and format.

## Constraints and acceptance

- Use British spelling, sentence case and plain words. Add new teaching terms to the glossary through its owner.
- Use existing colour/type tokens and accessible local visuals. Check keyboard operation, both themes and 390 px without page overflow.
- Show what was measured or what the code does. Distinguish recorded evidence, recomputation, worked arithmetic and unknown evidence.
- Use disposable authored data for all verification. Keep owner data and live Outpost out of every sample and check.
- Network transfers begin with an explicit learner action. Setup or assets can be offered explicitly. Opening a disclosure never starts training, changes settings or goes outside the lab.
- Preserve existing local access and private evidence controls, allowed source files and supported format boundaries.
- Batch 1 keeps the snippet wire contract and excludes currently owned embedding UI paths. Later integration coordinates directly with those owners. The controller owns shared README, glossary and Guides catalogue.
- Release each batch with an independent scoped review and relevant gates. A passing rendering check alone cannot establish that a command runs.

For the first increment, a test saves real generated Python from a disposable
checkpoint and invokes the documented shell command in a fresh process.
The shell and editor instructions work with spaces and apostrophes in paths.
The copied bytes and syntax-coloured code agree. The terminal fields match
the real selected token. The shared visual checks exercise keyboard/focus,
narrow width and both themes. Later increments repeat their actual commands
with disposable evidence and record the matches and limitations in the
coverage audit.
