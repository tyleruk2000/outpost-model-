# Default server suite timing

Ticket `lab-hny.41`. Measurements use the branch at `dc65228` as the baseline, on Linux with a four-CPU quota and a 32 GiB memory limit. Each run used its own temporary directory and normal access to the child process memory counter. The web suite, browser checks and other test jobs were stopped for the three consecutive baseline runs. The same 15 tests already marked slow were deselected by the default repository configuration.

The command was `cd server && uv run pytest --durations=30 --basetemp=<private directory>`. The lab, OpenMP, OpenBLAS and MKL thread settings were all set to one. The wall clock includes uv, Python startup, collection, tests and shutdown.

## Three consecutive baseline runs

| Run | Pytest seconds | Wall seconds | Result |
| --- | ---: | ---: | --- |
| 1 | 260.07 | 263.782 | 1,323 passed, 15 deselected |
| 2 | 262.83 | 266.276 | 1,323 passed, 15 deselected |
| 3 | 255.26 | 258.404 | 1,323 passed, 15 deselected |

## Slowest 30 entries from the first baseline

Pytest reports setup separately from the test call. A module fixture’s setup is charged to the first test using it.

| Seconds | Phase | Test |
| ---: | --- | --- |
| 22.74 | call | `tests/test_loop.py::test_tiny_model_overfits_small_text` |
| 7.64 | call | `tests/test_large_datasets.py::test_a_large_build_stays_under_a_memory_ceiling_far_below_reading_it_whole` |
| 6.84 | call | `tests/test_loop.py::test_resume_matches_uninterrupted` |
| 6.72 | setup | `tests/test_snippets.py::test_the_snippet_prints_what_the_panel_shows[tokens-full]` |
| 4.09 | call | `tests/test_dataset_builds.py::test_a_large_build_leaves_other_threads_their_speed` |
| 3.96 | call | `tests/test_experiments.py::test_losses_are_light_and_count_tokens_per_step` |
| 3.24 | call | `tests/test_exercises.py::test_exercise_suite[lab]` |
| 3.06 | call | `tests/test_runs_api.py::test_interrupted_run_can_continue` |
| 3.05 | call | `tests/test_runs_api.py::test_run_trains_to_finished_and_streams_events` |
| 2.97 | call | `tests/test_examples.py::test_example_runs[train_tiny.py]` |
| 2.94 | call | `tests/test_exercises.py::test_exercise_suite[learner]` |
| 2.87 | call | `tests/test_loop.py::test_reports_step_eval_and_checkpoint_rows` |
| 2.82 | call | `tests/test_examples.py::test_example_runs[read_attention.py]` |
| 2.56 | call | `tests/test_examples.py::test_example_runs[score_text.py]` |
| 2.52 | call | `tests/test_examples.py::test_example_runs[attention_numpy.py]` |
| 2.49 | call | `tests/test_examples.py::test_example_runs[sample.py]` |
| 2.48 | call | `tests/test_examples.py::test_example_runs[one_training_step.py]` |
| 2.38 | call | `tests/test_examples.py::test_example_runs[logit_lens.py]` |
| 2.30 | call | `tests/test_tokenisers_bpe.py::test_a_model_run_makes_progress_while_a_tokeniser_trains` |
| 2.24 | call | `tests/test_runs_api.py::test_pause_resume_stop` |
| 2.07 | call | `tests/test_runs_api.py::test_shutdown_gives_up_on_a_run_that_will_not_stop` |
| 2.05 | call | `tests/test_hardware.py::test_a_run_records_hardware_rows_apart_from_its_metrics_and_a_summary_at_the_end` |
| 2.03 | call | `tests/test_hardware.py::test_the_sampler_stops_at_shutdown_even_if_the_run_will_not` |
| 2.00 | call | `tests/test_downloads.py::test_the_speed_history_and_plan` |
| 1.87 | call | `tests/test_abilities.py::test_inspect_reports_why_an_ability_is_missing` |
| 1.86 | setup | `tests/test_neurons.py::test_a_build_reaches_ready_and_reports_progress` |
| 1.86 | call | `tests/test_neurons.py::test_one_build_at_a_time` |
| 1.79 | call | `tests/test_loop.py::test_training_steps_run_in_training_mode_after_an_evaluation` |
| 1.72 | setup | `tests/test_openai_api.py::test_every_route_is_refused_while_the_api_is_off` |
| 1.70 | setup | `tests/test_generate_api.py::test_stream_yields_each_step_then_done` |

## Changes and verification

The unchanged tests ran with pytest-xdist on two workers, scheduled by file, in 145.87 seconds (148.704 seconds wall clock). On the final configuration the default command passed the same 1,323 tests in 146.64 seconds (149.502 seconds wall clock). The final command used no thread settings from the invoking shell. The workers set defaults for small CPU models. Wall time fell 43.3% from the baseline median of 263.782 seconds. The comparison attributes the observed reduction to running modules on two workers. It did not measure a further speedup from fixture reuse.

Each worker now trains its character and byte-pair fixture once. Each test module gets its own copy of the files and a separately opened app. During the final run two character templates supplied nine module copies, and two BPE templates supplied four. In an isolation check, deliberately changing either checkpoint in one module left the other module’s independently loadable checkpoint intact. Building the BPE tokeniser and encoding its two splits still use real child interpreters. Sharing the closed fixture avoids repeating those launches just to recreate identical inputs. The tests for the eight example entry points and the two exercise modes still start fresh interpreters.

Five tests acquire an exclusive lock around setup, call and teardown: the checksum-lock latency check, the dataset-build and token-encoding thread-throughput checks, the hardware sampler's elapsed-time allowance, and the Medium trace latency check. Ordinary tests take the shared lock. A probe recorded eight intervals, three ordinary overlaps and no overlap with the serial case. All 15 existing slow tests kept their markings. No test was deleted, skipped, weakened or moved to the slow suite. `uv lock --check --offline` resolved 41 packages. These times describe this Linux CPU workspace; no performance measurement was made on a Mac or GPU.

The programme design now states its technical learning goals directly. A search across the project documentation, learner guides and teaching copy confirmed the wording was removed.

The web commit gate ran against a clean copy of this change. All 729 tests passed in 66 files (210.02 seconds while feature checks ran in other checkouts). Type checking and the production build passed. The performance ticket was closed with `bd close` and its JSONL export was checked.
