# Task 2a private preparation component

Base: bff932d. Working copy: /private/tmp/qwen-own-task2a. Six new files only.
Unreviewed implementation; Task 2 is NOT complete. No source approval, runtime
policy, worker, checkpoint, supervisor, store publication or public routes created.
No app registration, network, model/native execution, root edit or commit.

## Boundary and interfaces

- Optional qwen_examples.prepare.prepare_rows(tok, rows) takes an already checked
  original Qwen tokeniser and structurally admitted raw rows. It returns all
  {id, split, row, reason} outcomes. Train and heldout batches must be separate;
  mixed batches and more than 12 training rows refuse before tokeniser access.
  Parent must partition before creating the jobs, not merely before tokenisation.
- PreparedRow: id, split, input_ids, labels, pieces, token_bytes (lowercase hex per
  token), spans, assistant_start/end (exclusive end), generation_prefix_ids,
  generation_prefix_sha256, source_sha256. Spans preserve the fixed lesson's
  source-relative coordinates for source fragments and rendered absolute bytes
  for template fragments. Prefix hash is digest({rendered_prompt,input_ids});
  source hash is digest(the exact canonical ExampleRow dictionary).
- Parent qwen_preparation.partition_inputs(rows) accepts ExampleRow objects or
  schema-valid dictionaries; checks split/family/prompt separation, 1..12 training
  rows and returns train/heldout raw groups. No heldout reference enters train.
- build_preparation(rows,outcomes,identity,input_bytes=0) reconstructs source order
  from exact unique IDs, validates every row, creates an internal private store
  with all outcomes, exact 12-row schedule/use counts and admitted split counts.
  data_eligible means all rows admitted; available is always false. Store revision
  binds the complete record. It detaches mutable caller data before returning.
- require_start_data(store,rows,current_identity,input_bytes=0) reconstructs and
  compares the entire record, then rejects omissions. It is DATA eligibility,
  never runtime, current permission, custody or device admission.
- identity has exactly examples_revision, asset_revision, tokeniser_revision,
  template_revision, objective_revision, recipe_revision, runtime_revision,
  guard_revision, source_revision, permission_revision, split_revision,
  order_revision, effective_private. Split/order derive from supplied rows.
  Exact fixed asset/tokeniser/template/recipe/runtime are checked against unchanged
  chat_lesson_contract constants. Objective digest is canonical digest of string
  "answer-only-unshifted-labels-v1". Recipe/runtime digest their fixed dictionaries.
  Source/guard/examples/permission digests MUST be supplied from checked current
  receipts by the custodian; passing valid hex does not establish their authority.
- check_storage_budget(prepared_bytes,input_bytes) enforces 8 MiB prepared and
  16 MiB combined, with exact nonnegative integer counts. All retained/staged
  copies must be included. build_preparation counts full canonical store bytes;
  optional preparation bounds aggregate canonical outcome list bytes. Each parent
  outcome and optional row are limited to 256 KiB. Parent rejects a near-limit row
  if the outcome wrapper pushes it over the read envelope.
- additional_disk_bytes() is the 16 MiB reservation input ONLY. It does not prove
  volume admission. Task 2b must add it to existing budgets on EVERY affected
  volume, count staging copies, enforce read/output bounds before decoding or
  accumulating, and preserve native framing limits. Full store is not a protocol
  response or public catalogue/read page.

## Exact numerical assumptions

Pinned template bytes are assembled explicitly: system/user im_start/im_end,
passage markers, question, assistant no-thinking prefix with empty think block,
reference, one im_end (151645), trailing newline. Native template output MUST
match independently. Native full/prefix/answer-end IDs must agree at boundaries;
answer is nonempty, EOS is retained, prefix/trailing newline masked with -100.
No padding or truncation is introduced. Complete rows are at most 128 positions.
Raw bytes use the standard reversible GPT-2/Qwen byte alphabet and actual added
-token dictionary (not a numeric token threshold). All actual added-token strings
are rejected in content. Token bytes must reconstruct the complete rendered text.
Explicit assembly avoids substring searching when source repeats role names or
other source values. Source intersections can split UTF-8 bytes and mixed tokens.

Parent reconstructs the same expected bytes and intersections independently and
checks exact labels/prefix/source digests, strict types, ranges and lengths. It
cannot prove a token ID's actual vocabulary mapping without native source proof.
No decoder-piece truth or full numerical equivalence is claimed from stub tests.
Read-only fixed constants are a transitive custom source-lock dependency.

## Verification

Fresh command (server interpreter, no conftest/native fixture startup):
PYTHONPATH=server:examples/standard_tools /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest --noconftest -o addopts='' server/tests/test_qwen_examples_preparation.py examples/standard_tools/tests/test_qwen_examples.py -q
Result: 28 passed in 1.15 s. Output: tests.txt.

TDD observations: initial optional and parent tests failed for absent modules;
aggregate-bound test failed for missing bound; actual split/fixed-identity test
failed because mismatched identity was accepted, then passed after the checks.
Additional adversarial structural tests pass for bool/int aliases, nonfinite
pieces, bad hex, shifted labels, unmasked newline, masked EOS, prefix containing
answer, invented/overlapping coordinates, duplicate IDs, altered schedule,
128/129 positions, all train rows used for 1/4/12 rows, and >12 pre-tokeniser refusal.
Mixed wrapper/source token and byte-split accented character are covered.

33 original fixed lesson files were byte-compared against bff932d with identical
SHA256s in fixed-preservation-sha256.json. after-sha256.json freezes six new files;
task2a.patch contains only these new files.

## Outstanding root/Task 2b work

Independent review is required. Actual pinned tokeniser parity against frozen
original preparation is deferred to root's serial native lane. Real 12 updates,
base immutability, resume parity, device proof, source lock and custom runtime
approval are absent. No readiness may be inferred from these helpers.

Task 2b owns checked files, heavy lease and owner registration before constructor,
source/guard/runtime verification, aggregate prior-job guard, host thread admission,
constructor/reaping/watchdog/cancel handling, consent rechecks before work and
publication, separate heldout tokeniser process/files, bounded writer and atomic
publication, disk reservations, generic private-safe native failure reporting,
and correct custom protocol/global overrides. Unknown tokeniser exceptions are
not converted into row omissions; the process boundary must redact their text.
Parent and optional signatures deliberately do not implement prepare_examples
(asset,owned,lease,access), because that is the custody/store service boundary.

No whole-repository gates, frontend tests, native proof or real tokenizer test ran.

## Independent review correction

Independent review found one confirmed P2: _rows propagated Pydantic errors with
private input_value. Six new schema/Unicode tests across partition/build/Start
failed first, then passed after conversion to fixed invalid_row with suppressed
exception chaining. Tests inspect both message and rendered traceback. Original
reviewer probes now pass. No further substantive findings were reported.

Final combined verification: 34 supplied tests plus 3 reviewer probes, 37 passed
in 1.72 s; tests-review-fix.txt. privacy-red.txt records the six initial failures.
Full updated patch is task2a.patch, incremental correction task2a-review-fix.patch;
original patch retained as task2a-original.patch. after-sha256.json is updated.
Fixed-file inventory remains unchanged. Runtime and whole-app limitations above
still apply. Independent report: independent-review.md.
