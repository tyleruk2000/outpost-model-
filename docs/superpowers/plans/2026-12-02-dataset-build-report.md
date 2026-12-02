# Dataset build report — lab-uop

Scope is the existing dataset builder, authorised by the owner's all-backlog
request. Preserve every dataset and source; use disposable fixtures for checks.
This plan extends preparation teaching, not training or accelerator execution.

## What the learner should understand

Making a dataset reads sources, extracts usable text, cleans it, holds back a
checking split and writes records. It does not train a model. A report connects
those operations to actual elapsed time, processor time, resident memory and
saved output bytes. The learner can see why waiting for a source differs from
CPU work, and why memory is not the same thing as dataset size on disk.

## Existing implementation and measurement boundary

`datasets/builds.py` orchestrates a build on a server thread. The heavy reader
is already a dedicated spawned process in `build_process.py`. Source discovery,
extraction and Spark preparation can use separate children before the final
reader. A server-wide CPU or RSS delta cannot be called this dataset's usage.

Measure the orchestration thread's own CPU clock in that thread. Observe only
explicitly registered child process identities, using PID and creation time;
collect their cumulative self CPU and resident bytes, and any observed owned
descendants. Never add children CPU totals to the same children's self totals.
Report incomplete sampling, exited-before-read and unavailable access honestly.
Final child self measurements before its terminal queue message can cover short
workers that a periodic sampler misses. Abrupt termination keeps partial
evidence. Spark/JVM subprocess coverage must be explicit, not assumed.

Summed resident bytes can count shared physical pages more than once. Label the
scope and sampled peak; never call this exclusive physical RAM or machine RAM.
CPU utilisation uses processor seconds per wall second, with 100% meaning one
fully occupied logical CPU; it can exceed 100% across processes. No synthetic
zero samples, fabricated historical curves or GPU utilisation. Native text
preparation does not perform GPU computation; optional unobserved processors
must not inherit an unsupported hardware claim.

## Implementation and verification order

1. Add a bounded, versioned measurement record and collector with injectable
   clocks/process observations. Red tests cover identity reuse, disappeared
   children, missing access, shared-page scope, monotonic wall time, finite
   counters and bounded graph storage. Sample at a modest fixed interval and
   state any aggregation explicitly.
2. Instrument actual `_run`, `_read_in_child` and child terminal messages.
   Keep collection optional for internal calls that are not dataset builds.
   Source preparation and reading have distinct stages. Failed, cancelled and
   interrupted jobs retain only measurements actually obtained.
3. Persist the latest attempt report as an optional dataset metadata field,
   under the existing build registration/publication lock and owned-folder
   checks. No late writer may resurrect a deleted dataset or overwrite a newer
   retry. Preserve report on failure/cancellation; startup interruption does not
   invent an end time. Older metadata remains `Not recorded`. Bound readers and
   sizes and keep raw host paths/private source text out of the report.
4. Add Build report to the existing detail view, using the existing chart/table
   components. Show preparation stages, recorded outcome, wall and CPU time,
   sample coverage, memory chart/peak, GPU applicability, saved file bytes and
   actual kept/skipped/cleaning counts. Every visual has units, source, scale,
   scope and an interpretive sentence; raw readings remain accessible.
5. Verify real small and background builds, two concurrent builds without
   cross-attribution, cancellation/retry, reset/delete during late child exit,
   failure, unavailable sensors and legacy records. Include native and optional
   processor boundaries. Browser checks use keyboard and 390/desktop in both
   themes, actual authored text and no changes to owner data.
6. Update the dataset guide, glossary when adding terms, README and measurement
   architecture. Independent review, full gates and an authored browser run are
   required before closing the ticket.

Do not close this ticket for a whole-process snapshot that omits these scope
requirements. At the time this plan was written, no report collector or UI was
implemented; current active gates cover the preceding backlog batch.
