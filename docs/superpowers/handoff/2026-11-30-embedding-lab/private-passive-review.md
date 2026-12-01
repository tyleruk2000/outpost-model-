# Independent private model copy and passive status review

## Verdicts

- **Specification:** Approve the runtime changes for both tickets. Before closing lab-3uy.1, update the compatible API guide wording in `docs/architecture.md:317–319` to describe the run's private training input and possible repetition after training. The model listing admits a run with any available save, so a sole step-0 save qualifies. The glossary’s private-dataset definition at `docs/glossary.md:915` also describes when the privacy mark is recorded imprecisely. The same stale explanation appears in the module docstrings at `server/modellab/openai/routes.py:12–14` and `server/modellab/chat/routes.py:16–17`.
- **Quality:** Approve the seven-path patch. No code findings require correction. The remainder is a documentation follow-up and the integrated release gates.

## Evidence

I verified the package SHA-256 `b4f9af23033cb903966dd427ee6d60e19408514eca097c8460985e6137bc2ac3`, the three recorded hash lists, all seven files in the frozen candidate, and clean forward and reverse patch checks.

The shared browser warning and named API warning describe the private dataset at run scope and make repetition conditional on training. The exact-reader refusal stays generic. The patch leaves warning fields, dataset names where intentional, consent keys and checks, and the refusal before storage access in their existing paths. Explore, Chat, recorded Chat and the training lesson use the shared warning. The microscope and scratch view already have neutral local wording. Existing public and missing-metadata behaviours follow the same branches.

The new private server test uses actual saves at 0 and 24. It checks the exact 403 body, no-store, and explicit success on both for the model-state path, and refusal and confirmed Chat streams for both. The compatible lookup and completion check the named warning and confirmation semantics. The disposable browser record shows real Chat replies at 0 and 3 with exactly two explicit confirmed requests and none while unchecked, revoked or reopened. The shared component test checks that acknowledgement belongs to the run across a save change, then resets on reopening.

The Recorder catch stays inside passive pairing verification and conservatively returns unverified. The caller reports busy. That change introduces zero extra reads, writes or recovery calls. The tests start with valid paired idle evidence, then check both pairing records with real invalid bytes and with a simulated bounded-reader decoder exception. Repeated status calls check HTTP 200, no-store, busy, unchanged file lists, bytes and modification times, and unchanged service ownership and cleanup state. Recovery and Docker are trapped. The regression proves the decoder exception handling by injection. The integration review’s isolated CPython 3.15.2 measurements decoded the sampled deeply nested JSON within the size cap, so the package makes no claim that the local decoder raised natively.

The supplied logs record 111 focused server passes with one skip, 126 focused web passes, and one disposable Chromium pass. I checked the source, recorded logs and browser JSON without rerunning the unchanged suites or using the live service.

## Documentation correction re-review

**Specification and quality approved.** All four wording findings are resolved.

- `docs/architecture.md` correctly associates the compatible API warning with private training input, including a run whose only file is the initial save. The warning fields, qualified repetition and completion refusal match the endpoint code.
- `docs/glossary.md` correctly places the saved privacy mark at run setup and explains that an initial save carries the warning. Repetition is conditional on training.
- `server/modellab/chat/routes.py` accurately describes the same confirmation for both generation routes, including an initial save, before weight loading or streaming.
- `server/modellab/openai/routes.py` accurately covers both compatible model listing and lookup, and the completion's confirmation rule. It distinguishes the run's input from what training may make the model repeat.

I verified patch SHA-256 `5a56298972b46b288823dae71d56ea9b46151150aa3fe7c423ed5a1dc3d92971`, before and after hashes, and clean forward and reverse patch checks. An independent AST comparison confirmed both Python edits change only the module docstring. The seven original approved source files still match their hashes. The supplied log records 26 documentation and permission test passes. The package report now explicitly records the bounded nesting samples that decoded locally and the use of an injected exception in the regression. I found no introduced breakage and did not rerun the suites.
