# Proof-only bounded sampled-process settlement

Private candidate `/private/tmp/gpt2-acceptance-settlement-wait/tree`; baseline recorded in `BASE` (6e0aec2). Two proof-only files changed, no production app/model/worker/policy/source-lock changes, model jobs, real app jobs or real global-lock probes.

Patch SHA256 `0f5668ca35dee315da61b1e147cecd5a22442ab9f0de63e54431f91f0cb48a9b`.
Runner before `757c900868f746901c573bdf04738d1b2fbd931689bb8891e15aaa330befea3f`, after `b97534492396c151f4cf0914c22c624a9d40e70cc972454fa5f2c0cd7699422b`.
Exact hashes in `hashes.json`; patch apply-check passed against baseline.

## Diagnosis

Read-only round2 inspection confirms server42430 exited0, but immediate sampled-identity verification refused before restart; failure evidence and acceptance_complete=false were retained. PID42432 was sampled near startup and remained in the final samples. Those records do not include its command line, so its historical identity as a resource tracker remains **unproven**.

The local CPython multiprocessing resource_tracker implementation documents a separate pipe-reading process which exits when the writers close and EOF arrives. Model lab's dataset builder uses a spawn context and Queue, which can start it. A separate harmless Queue reproduction positively identified the exact helper command `from multiprocessing.resource_tracker import main;main(6)` at PID42838, creation1796321364.917104. Parent42837 exited0; the exact helper identity was still live0.000313s after parent wait and absent0.015483s later. No signals were sent. Raw record: `multiprocessing-observation.json`.

This reproduces asynchronous helper settlement without an app/model and supports the timing explanation, but does not retrospectively prove what42432 was.

## Narrow correction

`Sampler.require_sampled_exits` now permits a fixed default maximum5-second settlement interval, using one monotonic deadline and at most50ms sleeps. Every poll checks each recorded exact PID+creation time. PID reuse remains distinguished. Zombies remain pending; missing identities count as exited. Access/inspection refusal is immediately unavailable, never ignored. No process is signalled and no identity is excluded by guessed name.

Timeout arguments are strictly finite, nonboolean and0..5 seconds; the production proof hook uses the unchanged no-argument default5. There is no per-process or retry deadline reset. The native flock probe still runs only after every sampled identity is confirmed gone. Unconfirmed custody still prevents same-object restart.

Success records the actual elapsed/maximum wait and empty remaining identities. Failure records remaining/unknown exact identities and elapsed/maximum wait in `server-N-custody-unconfirmed.json`, preserving prior exit and original execution/sampler/custody errors. Unobserved processes and watchdog joins remain explicitly outside this evidence. No historical result is relabelled successful.

## Actual RED/GREEN

Three focused RED regressions (`red.log`) covered delayed natural exit, persistent live child timeout and inaccessible identity. Final suite **36 passed,1 skipped in1.64s** (`final-tests.log`). The skip is the pre-existing opt-in app test.

The delayed harmless Python child exited naturally and was reaped by its test owner within a1-second bound. The persistent harmless child remained alive after the actual0.1-second proof timeout; only test cleanup then terminated/reaped it. An access-denied identity refused immediately. Additional checks reject negative, greater-than5, NaN and boolean waits. Existing strict restart/PID reuse/lock/evidence tests remain green. All test children and threads settled. No model/app/global-lock jobs ran.

```sh
/Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest \
/private/tmp/gpt2-acceptance-settlement-wait/tree/examples/standard_tools/tests/test_gpt2_product_acceptance.py -q -n 0
```

Actual round3 execution and independent review remain root-owned. The separate fault-runner sampler still has its original immediate exit check; it is not silently changed in this two-file delta and may need the same bounded observation behaviour before its later real stages.
