# Local GPT-2 product acceptance

Status: normal API, browser and fault recovery components independently accepted;
queue replacement and final production approval remain pending. This is not a
release receipt.

## Exact execution boundary

The frozen product worker revision is
`3907d24ab05d413f03f5da2b7345852051413b02dcc7f963cc160ad3a75259f1`.
The acceptance runner also records all application Python source identities,
policy, runtime and original inventories. Subsequent mobile and documentation
changes did not change that backend freeze. The actual environment and limits
are recorded in `runtime/gpt2_product/policy.json` and the archived raw evidence.

Both inputs were locally authored random models: a standard 124-million-parameter
GPT-2 bundle and a separate 3,480-parameter development bundle. No pretrained
weights were downloaded, and no owner model or dataset was trained. The trials
establish numerical and lifecycle mechanics, not language quality.

## Completed components

| Component | Recorded outcome | Independent evidence |
| --- | --- | --- |
| Normal API, both sizes | Admission, prose preparation, three updates, Stop after one, fresh-server Continue to three, matched comparison | [Round 8](product-acceptance-round8/) |
| Original source unavailable | Owned saved reads, continuation and comparison succeeded while the disposable source directory was moved; originals restored | [Round 8](product-acceptance-round8/) |
| Maximum original goal | Standard child `df5289e3dd6c` completed 40 updates and all 41 saved states, then compared zero and 40 | [Round 8](product-acceptance-round8/) |
| Numerical review | Restart pairs matched named tensors and comparable metadata; zero adapter/optimiser, scalar AdamW reconstruction and all comparison vectors checked | [Round 8](product-acceptance-round8/) |
| Real browser | Actual scan → admit → prepare → three-update child → read → compare; Enter actions, exact IDs/revisions/losses, desktop/mobile and both themes | [Browser evidence](product-browser-acceptance/) |
| Mobile regression | Dictionary fingerprint initially made the page 503 px wide at 390 px; narrow code wrapping fixed the reproduced failure | [Browser evidence](product-browser-acceptance/) |

Main API evidence recorded 16 operations and 69 actual child exits, with all 83
sampled process identities gone. Peak recorded child RSS was 2,452,619,264 bytes;
job and temporary observations were 647,108,290 and 576,385,379 bytes. These are
sampled/recorded observations, not a claim about unobserved peaks or threads.
The raw review establishes the scope of each cleanup check.

## Checks and outstanding work

The post-round-8 full server gate passed 4,894 tests with 21 skips and one existing
retention fork deprecation warning. After the mobile correction, the full web
gate passed 1,806 tests across 152 files; type checking and production build
passed. The later guide changes passed 23 documentation/Guides checks. The final
combined release still needs the appropriate end-to-end and changed-scope checks.

The new standard child `ce897fab5a6f` passed the genuine unchanged 900-second
deadline check: it failed while paused, preserved its exact committed step-zero
prefix and settled cleanup. The subsequent storage stage failed its assertion
because it counted `launch.json` metadata as actual process launch. Raw records
show an additional registered constructor that explicitly never attempted launch;
an independent audit confirmed that prelaunch boundary and preserved prefix. A
separately reviewed successor helper recorded an explicit reconciliation while
retaining the failed stage. Actual changed-owned-base refusal and subsequent
unchanged-goal40 recovery passed. Independent audit matched all41 saved states
to the control, verified unchanged sources/bases/prefix and confirmed recorded
process cleanup and the current settlement guard. See the archived successor
evidence linked below.

The queue-replacement helper is reviewed but not executed. The harmless scheduler
custody test passed, and nine existing cancellation/injected-memory checks passed;
independent review accepted their narrow scope. See [fault evidence](product-fault-acceptance/).
Injected available-memory branches remain separate from real host pressure; no
large pressure allocation was performed.

No matching production approval has been installed and the owner’s running
release has not changed. Final activation, backup, deployment and exact
owner-data preservation evidence will be recorded only after those actions.
The custom Qwen example path remains a separate unfinished component of the
approved own-model design.
