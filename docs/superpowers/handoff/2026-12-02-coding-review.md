# Independent coding laboratory review

Reviewed the working source against the 2 December specification and plan, starting from main at `38629b0`. The coordinator subsequently assigned the corrections below to this reviewer.

## Isolation and execution

The only Python execution control route is in the separately launched helper. Its launcher binds a fresh socket to 127.0.0.1. Each control request requires the exact host, the matching origin, the per-launch bearer key and JSON. The source file moves through standard input into a fresh container. The ordinary application route exposes editing and file transfer. The helper serves its bundled assets through Starlette’s static file handler. Console output and debugger values render as React text.

The image build context allowlists the worker and its package manifests. The image fixes the base digest and uses the CPU package lock. At run time the container uses a non-root identity, a read-only root, a temporary working directory, a separate network namespace with external networking disabled, dropped capabilities, process and memory limits, one CPU and a time limit. The command supplies no host directories or engine socket. Both the host and the container enforce a deadline.

The worker compiles the edited file and uses CPython’s pdb to run it and select its current frame. PyTorch calculates the displayed forward pass, gradient and weight update. I also checked stepping out of a learner-written function at its return statement. Both Step over and Step into reached the next statement in the caller.

## Findings and corrections

| Finding | Correction and regression |
| --- | --- |
| The Docker CLI used the operator’s normal configuration for container creation. Configured proxy addresses can include credentials. Image preparation also followed the selected builder, including a remote one. | Runtime resolves the selected local socket, supplies it explicitly, and uses a private empty client configuration and restricted process environment for engine calls. Preparation requires a local socket and selects its default builder. A real-container regression checks that a synthetic configured proxy stays outside the experiment. A separate test rejects remote preparation before starting a build. |
| The helper assumed a failed create acknowledgement meant the daemon had allocated nothing. A failed removal then left the browser unable to retry with its former session ID. Docker’s simultaneous automatic removal also produced a transient failure in the real suite. | The session claims cleanup responsibility before creation. Admission waits for confirmed removal of the previous generated name, including after a temporary Docker outage. Close drains the attached process and waits for Docker’s automatic removal within a deadline. Tests cover a lost acknowledgement, failed removal, retry, automatic removal and subsequent admission. |
| An asynchronous file import could complete after a run started, replacing the displayed source while Python was running the previous file. | The editor, breakpoints and run controls lock during file reading. A delayed file test checks that Run and Debug stay disabled until the chosen file is visible. |
| Character-based preview limits exceeded the specified 512 UTF-8 bytes. A legitimate debugger frame could also exceed the stream’s 64 KiB line limit while still fitting the 128 KiB session budget. | Worker and host apply the byte cap at character boundaries. The host accepts records up to the session budget. The real worker test covers Unicode, and the container test reads a 32-variable frame with more than 64 KiB of escaped wire data. |
| JSON numbers rounded wide integer tensor cells in JavaScript. The int64 value 9007199254740993 would appear as 9007199254740992. | The worker sends decimal strings for integers outside the safe JavaScript range. A real PyTorch tensor test checks the exact digits. The guide explains this representation. |
| The repository’s direct-dependency table omitted the new editor packages. | Added CodeMirror and Lezer package versions and licences, the CPU image lock and the path to bundled notices. I inspected the emitted notice file for the package names, copyright and MIT text. |

## Verification

The focused web suite passed all three tests, including the deferred file import. TypeScript type checking passed. The preparation script built the revised CPU image on arm64 Docker Desktop. The shared production build, full repository gates and browser checks are coordinated separately for the integrated batch. The x86-64 image was not run during this review.

After rebuilding, the final Docker-enabled command passed all 12 tests in 21.82 seconds. It covered two actual edited model runs, pausing and stepping, zero and non-zero weight changes, stop, expiry, output budget, cleanup, recovery, proxy isolation and the full-sized debugger frame.

```sh
cd server
MODELLAB_TEST_CODING_CONTAINER=1 .venv/bin/python -m pytest -n0 -q tests/test_coding_laboratory.py
```
