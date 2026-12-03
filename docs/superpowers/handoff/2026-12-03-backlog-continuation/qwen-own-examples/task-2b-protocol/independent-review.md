# Own Qwen Task2b component1 independent review

Accepted at pure protocol/identity component scope. No actionable findings.

Reviewed `/private/tmp/qwen-own-task2b` against approved Task2 and the accepted Task2a interfaces. Verified patch SHA256 `e2759d188b4c23bdbd7e3c6d91312e6fd49f0cb1c51327683876822886fdb91c`; reconstructed each of its four added files and byte-compared it to the candidate. Independently recorded exact file hashes in `/private/tmp/qwen-task2b-component1-independent-hashes.json`.

Wire validation has distinct custom version and direction tags, exact envelope and command payload fields, duplicate-key/nonfinite/invalid-Unicode refusal, fixed private-safe errors, exact integer bounds excluding booleans, 8192-byte requests and 262144-byte replies. Bulk results carry only bounded content-hash/byte-count metadata. The protocol intentionally does not perform live sequence matching, state transitions or source/file validation; its module documents those as supervisor obligations.

Identity validates the complete fourteen revision fields, CPU/fresh-optimiser origin and strict privacy flag. Replay comparison requires exact identity equality, including permission and private floor. Training schedule binds exact order and twelve uses over 1..12 unique bounded IDs. Saved-step cursor equality uses only supported saves. Inbox metadata rejects mixed heldout/train rows, duplicate IDs, path extras and invalid byte counts and detaches row dictionaries. These are structural bindings, not an assertion that a supplied digest or historical permission authorises work.

Fresh independent supplied test command from candidate root:

`PYTHONPATH=examples/standard_tools /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest --noconftest -o addopts='' examples/standard_tools/tests/test_qwen_examples_protocol.py examples/standard_tools/tests/test_qwen_examples_identity.py examples/standard_tools/tests/test_qwen_examples.py -q`

Result: **29 passed in 0.09s**. Independent `/private/tmp/test_qwen_task2b_protocol_review.py`: **22 passed in 0.79s**. Additional probes cover exact request/reply byte boundaries and one-byte overflow, save-reply boolean aliases/byte overflow, malformed private input with rendered traceback checks, and changed values in every one of fourteen revision fields.

No source proof, actual tokeniser/model execution, current consent verification, held-file digest verification, command sequencing, checkpoint serialization, parent custody, runtime readiness or full Task2 acceptance is implied. No root edits, native jobs, network, broad gates or source-lock changes were performed. Future integration must bind request sequence/command and receipts to the actual live operation and checked files, and enforce the already approved separation of heldout references before child allocation.
