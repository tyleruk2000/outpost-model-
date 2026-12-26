"""The lab's lock on its catalogue (the data folder), shared by cooperating processes on one host.

It is not about checkpoints. It does anything only in a data folder the owner has
enrolled by hand: there one running lab is elected the owner and other processes read
as admitted readers. Datasets, tokenisers, runs, Explore, downloads and other features
start their background work through `owner` (`start_thread`, `run_in_threadpool`,
`to_thread`), so an elected lab keeps its lease until that work has settled.

- `admission`: the enrolment files and locks of one catalogue, and `enrol`, which makes them;
- `runtime`: admission as the lab uses it: errors, readers and an operation's folder;
- `owner`: the elected owner a running lab keeps until its real work has settled.

Checkpoint retention (`modellab.training.retention`) is one of its users. Until
lab-hhq.22 these modules were `modellab.retention_admission`, `retention_runtime` and
`retention_host`; those names still import, as the same module objects, for the
source-locked files and the enrolment command that name them.
"""
