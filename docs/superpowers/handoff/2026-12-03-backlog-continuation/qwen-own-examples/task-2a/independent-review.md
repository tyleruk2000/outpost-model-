# Own Qwen Task2a independent component review

Verdict: changes required for one P2 privacy finding. No other confirmed substantive finding. This verdict is limited to the six pure preparation/helper files, not full Task2 or runtime readiness.

Frozen patch verified: `7f83a960d07e136aa2bc3208d5345f390cc89de5d3066eeb829ade44aa935b6f`. All six actual file hashes match after-sha256.json. All 33 actual fixed-lesson file hashes match both recorded baseline and after values in fixed-preservation-sha256.json. Review took place only in `/private/tmp/qwen-own-task2a`.

## P2: parent row-validation exceptions include private source values

`server/modellab/fine_tuning/qwen_preparation.py:39` directly propagates Pydantic ValidationError from ExampleRow.model_validate. A rejected row containing an extra field with private text produces an exception string with `input_value=<private text>` and the arbitrary field name. Both public pure entry points partition_inputs and build_preparation expose that error. This violates the requested private-safe validation-error boundary and creates an easy accidental logging/status propagation path when the future custodian uses these helpers. This is a component error-surface finding, not a claim that a public route currently exists or already leaked data.

Independent regression `/private/tmp/test_qwen_task2a_review.py`, output `/private/tmp/qwen-task2a-independent-probes.log`: two tests fail by observing a sentinel in the exception string; a third test passes verifying that heldout omissions preserve all twelve planned training uses but block Start data eligibility. Translate schema/Unicode failures to a fixed bounded reason with suppressed exception chaining; do not preserve the validation object's input payload or arbitrary field names in returned errors. Test malformed content as well as unknown fields and both entry points (the common validator should cover require_start_data too).

## Verified scope and evidence

Read the approved Task2 plan and complete new optional/parent implementation and tests. Source-byte intervals are explicitly assembled, not found by substring search. Parent reconstruction checks exact UTF-8 bytes and template/source intersections, including mixed tokens, source-relative coordinates, prefix and answer boundaries, retained EOS and masked trailing newline. The optional helper verifies template output and independently encoded prefix/full/answer-end token boundaries, rejects actual added-token content, and never truncates.

Parent schema validation requires all three nonempty splits, rejects family/rendered-prompt cross-split leakage, partitions heldout references away from training input, and binds split/order/fixed asset-tokeniser-template-recipe-runtime identities. Schedule is twelve updates in original training order, requires 1..12 training rows and includes each admitted row. All outcomes remain recorded, and any omission blocks require_start_data. Available remains false even for data_eligible records. Budget checks cover exact integer 8MiB prepared/16MiB combined counts and 256KiB row/outcome envelopes; actual file/volume admission and accumulated input bounds remain explicitly Task2b obligations.

Independent supplied command, from candidate root:

`PYTHONPATH=server:examples/standard_tools /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest --noconftest -o addopts='' server/tests/test_qwen_examples_preparation.py examples/standard_tools/tests/test_qwen_examples.py -q`

Result: 28 passed in 1.15s. Independent probes: 2 expected failures and 1 pass in 2.17s.

The structural tokeniser doubles do not establish the original Qwen tokeniser's actual token mapping, per-position decoder text or numerical parity. Supplied digest-shaped source/guard/permission fields likewise confer no current authority. The component report honestly leaves these, runtime proof, checked inputs, private consent, separate native jobs, constructor/reaping custody, source closure and atomic publication to Task2b/root. No actual tokeniser/model/native job, root edit, network, global lock probe or full gate was performed.

## Same-reviewer privacy correction — accepted

Independently inspected exact incremental patch `6b58efb690ecb0026c93bfdfac9e37f101c83fc4be74106e202f3172173ab2c2` and revised full patch `e4f43efe1fb0392d5c9a90c4155066db1c49520fd7ee4e79ffa8fdf647e48955`. The only production delta wraps source-row schema validation and translates ValueError/UnicodeError into fixed `invalid_row` with suppressed exception chaining. It preserves rejection, rather than treating malformed rows as omissions. Six regressions cover unknown fields and malformed Unicode through partition, build and Start; rendered traceback checks exclude the private sentinel.

Fresh independent combined run of both supplied test files plus the original three independent probes: **37 passed in 1.70s**. Reverified both exact patch hashes, all six frozen source/test files and all 33 actual unchanged fixed-lesson files. The original two privacy probes now pass. No remaining actionable finding.

Task2a pure component accepted at this revised identity. All previously stated scope limits remain: this does not accept a guarded service, actual tokenizer parity, native execution, private permission authority, runtime source proof or readiness. No root writes or native work performed.
