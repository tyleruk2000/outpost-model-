# Task 9 scaffold fix1 — frozen for root review

Private candidate: `/private/tmp/gpt2-product-task9-scaffold-fix1/tree`.
Two files only; no root edits, production policy/source-lock changes, native model jobs, downloads or owner data.

- Full patch SHA256: `8d4fdd19aae9f0619693a12f7361da25529d88770f63cbfce315b8277e63c109`.
- Incremental fix patch SHA256: `647cebd832bdf1027cbfaaa399665ac6b90380378edcb8c075e52946b15907c4`.
- Runner SHA256: `13517da1502c11ad29a2dbc586ba010344bca443e37238a3e3f33d6d7b59c60c`.
- Before/after file hashes in `hashes.json`. Full patch apply-check passed against an empty private tree.

## Review corrections and actual evidence

1. **Virtualenv invocation preserved.** `execute` passes `Path(args.python).absolute()` instead of resolving the interpreter symlink to its base interpreter. A concrete execute-path regression first failed with the resolved base path (`red.log`) and now passes. Invocation still uses an explicit absolute executable path.
2. **Foreign listener refused before mutations.** `Server` pins the private parent/data inode and mode identities before launch. Readiness requests `/api/system`, requires exact disposable data directory and `network is False`, pins the acceptance marker, and checks that the launched process is still alive before and after. Every bound runner API operation repeats this identity check. A harmless disposable foreign loopback fixture reproduced the old acceptance of any200 (`listener-red.log`); fixed runner refuses it before a POST. A replaced disposable data directory also refuses before Popen. No existing owner or unrelated live listener was contacted.
3. **Real Uvicorn shutdown composition checked.** The first real empty-source app test exposed that Uvicorn completes its lifespan, restores the original signal handlers and re-raises SIGTERM, giving -15. Historical evidence retained in `green.log` and `app-evidence/modellab-gpt2-acceptance-r5353tly/`. Following root's ruling, the launch wrapper installs a benign original SIGTERM handler before `LabServer.run`. Uvicorn still installs its normal graceful shutdown handler, executes the actual production lifecycle, restores the benign handler and re-raises; the wrapper then returns0. There is no log-substring safety authority and -15 is still rejected by `Server.close`.
4. Final real empty-app test starts, reads sources[], closes/reaps, restarts a different PID against the same marker, reads sources[] and closes/reaps again. Actual PIDs32158 and32160 each returned0; raw logs and exit records retained in `app-evidence/modellab-gpt2-acceptance-071wncnv/`. Test cleanup removed only the new disposable root after copying evidence. No configured sources and no gpt2 native worker directory existed. This exercises the actual root `create_app`, `LabServer`, virtualenv and application lifespan without a model job.

Final command:

```sh
MODELLAB_ACCEPTANCE_TEST_INSTALLATION=/Users/tylerallen/Documents/projects/outpost-model- \
MODELLAB_ACCEPTANCE_TEST_EVIDENCE=/private/tmp/gpt2-product-task9-scaffold-fix1/app-evidence \
/Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest \
/private/tmp/gpt2-product-task9-scaffold-fix1/tree/examples/standard_tools/tests/test_gpt2_product_acceptance.py -q -n 0
```

**22 passed in5.37s** (`final-tests.log`), including real empty-app startup/restart/shutdown and bounded real loopback fixtures. Without the explicit test installation environment variable, only that real-app test is skipped. No model execution occurred.

## ABI check and remaining scope

Checked current source contracts: dataset response uses fingerprint and ready/building; product scan/admit/prepare/compare return JobInfo with complete/result; Start returns RunInfo, Continue uses existing `/api/runs/{id}/continue`; lineage is config.gpt2_product.identity.lineage_revision. Checkpoint paths are runs/{id}/gpt2/checkpoints/step_N/step-N.safetensors. Numerical metadata contains manifest plus product; product identity excludes only run_id/lineage_revision for equal-goal independent-run parity. Named moments/counters are optim/{adapter-name}/{exp_avg,exp_avg_sq,step}; scalar reconstruction uses saved m/v, not a claimed independent gradient. These are read-only source checks; actual model API execution remains pending.

All scope, orchestration and outstanding acceptance requirements in the original `/private/tmp/gpt2-product-task9-scaffold-package/REPORT.md` remain. In particular, real model/guard/resource/refusal/browser acceptance remains incomplete; `acceptance_complete=false` and no approval is generated. Root must freeze the joined execution sources and authorise the heavy lane. Preserve live child/process-group/lock/watchdog checks during heavy proof; a zero server exit alone is not that proof.

Root supplied the separate development fixture `/private/tmp/gpt2-product-development-authored/base`, pending its independent fixture review. After final freeze and explicit authorisation only, the intended command is:

```sh
/Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python \
<frozen-installation>/examples/standard_tools/gpt2_product/acceptance.py run --execute \
--installation <frozen-installation> \
--python /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python \
--port 8397 \
--standard /private/tmp/gpt2-fullsize-authored-v3/base \
--development /private/tmp/gpt2-product-development-authored/base
```

This command has **not** been run.

## Development-first ordering

Root requested the development scenario precede any standard allocation. The concrete execute/configuration regression first failed against standard-first order (`order-red.log`); the runner now writes configured sources development then standard, which sources() preserves. Development admission/preparation/goal3/Stop/Continue/comparison must all finish before standard admission. No extra option or production change was added. The final22-test run includes another pair of empty-source app processes with zero exits, retained in app-evidence.
