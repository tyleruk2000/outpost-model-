# Runnable real-world guide examples

Tasklab-tu7.1, root-owned documentation only. Scope is six existing real-world
chapters plus the exact Guides source allowlist for seven linked example files.
No Python programme or server behaviour changed.

Added a fresh temporary-folder Terminal command, explicit editor filename,
exact quoted Python invocation, standard-library/runtime/inputs explanation and
cleanup instructions for eight complete programmes. Each remains an authored
worked calculation, not a claim of model measurements. Agent host examples
explicitly use scripted proposals and make no LLM call. Existing optional
Ollama/Outpost commands remain conditional on their separately described local
prerequisites and were not executed against a live service.

Verified each Python body is byte-identical before/after. Executed all eight
first to establish actual outputs; then executed each exact new documented
Terminal setup and command with the editor action reproduced by writing that
unchanged body. Fresh directories had spaces and an apostrophe in their parent
path. All eight commands exited0, outputs matched and practice directories were
removed. Proof `/private/tmp/modellab-real-world-command-proof.json` records
document/programme hashes, exact command and stdout.

Outputs: family counts1/1/1; smoothed tool0.6/loss0.511 and return0.2/loss1.609;
cosines1/.8/0; rank fusionB0.1667,C/A0.0909; budget220 and unknownmarker9;
read-host refusal/availableFalse/duplicate; bookingrefusals with one successful
idempotent receipt; both ranking means0.75.

Frozen seven-path source from0fcf914:
`/private/tmp/modellab-real-world-docs-mak4qsc6`; manifest
`/private/tmp/modellab-real-world-docs-source.json`. Scoped patch
`/private/tmp/modellab-real-world-docs.patch` SHA256
`6b555bee4485da0903c593f41600067745018af971b3333e75f7adeec956c94b`.

Commands on that isolated source:
- explicitPYTHONPATH uv run --offline pytest -n0 tests/test_docs.py -q:
  21passed0.50s.
- pnpm exec vitest run src/features/guides:22passed3files.
- pnpm build:passed.
Logs `/private/tmp/modellab-real-world-docs-{server,web,build}.log`.

Rendered checks passed on the same snapshot: the two existing guide keyboard
journeys passed in 8.2 seconds. A separate temporary probe opened each of the
six changed chapters at 1440/390 px in both themes (24 chapter visits), copied
the exact setup command by keyboard, verified clipboard bytes and no horizontal
page overflow, then opened all seven allowlisted example files at each layout.
All four probe journeys passed in 31.4 seconds with no page errors. External
browser requests were blocked. Probe/log/screenshots are in
`/private/tmp/modellab-real-world-command-browser` and its adjacent log.
Independent review remains pending. Do not confuse current
working guideAssets.ts with this freeze: root subsequently added approved
playback source links, which are separate task11A changes. A and Chat public
guides and README additions are outside this patch. No owner data/Outpost edits.

## Correction round 1

Filled the omitted optional-service lifecycle in serving, search and RAG. Each
now explicitly needs the prepared local service running at its loopback address;
Chat needs an already installed selected local chat model. Commands run in
Terminal from any folder, print their result, and do not launch the service or
install a model. Stop only a practice instance the learner started, through its
launcher or Ctrl+C in its foreground Terminal. Leave pre-existing shared
services alone. The RAG exercise uses a disposable library and removes only
that fixture after its dedicated test instance stops. No actual Outpost/Ollama
call or shutdown was performed during verification.

Fix-only three-path patch against the prior frozen source:
`/private/tmp/modellab-real-world-docs-fix1.patch`, SHA256
`f46e089e59c2dfbdde2def1bee1e1b040e3894843b2dd9172f2ff5aa92b0b4a3`.
Final eight-path source `/private/tmp/modellab-real-world-docs-fix1-zl68wo7k`;
manifest `/private/tmp/modellab-real-world-docs-fix1-source.json`. The exact
eight standalone Python bodies and invocations remain unchanged.

On that source: explicitPYTHONPATH uv run --offline pytest -n0 tests/test_docs.py
-q passed21 in0.47s. The actual browser probe now includes serving as well:
7chapters at4width/theme combinations (28article visits), keyboard-copy checks
on the six Python chapters, all seven source pages per combination, and no
horizontal page overflow. Four journeys passed33.8s. Logs are
`/private/tmp/modellab-real-world-docs-fix1-server.log` and
`/private/tmp/modellab-real-world-docs-fix1-browser.log`; no page errors or
external traffic. Both inherited colour variables were removed for this runner
to avoid the earlier environment warning. Independent fix review is pending.
