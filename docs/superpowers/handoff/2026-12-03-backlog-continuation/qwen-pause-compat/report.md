# Pause callback compatibility fix

One-file production patch against the current root worker snapshot, including the root unsettled-job guards. The launched TrainContext calls _wait_if_paused() with zero arguments when pause_health is None; only a present Qwen native health callback is passed as an argument. The callback is read dynamically when waiting, retaining Qwen lifecycle checks. No other worker behaviour or source changed. Root files were not edited.

RED evidence: existing-red.log preserves the two original full-gate GPT failures. red.log independently reproduces the same TypeError through an actual _launch-created context in the isolated tree. The standalone proof then assigns a real callback to that context and asserts the actual paused wait invokes it and propagates its TimeoutError.

GREEN: four named checks pass in 2.30 seconds (green.log):
- test_initial_checkpoint.py::test_pause_then_stop_before_initial_save_can_start_cleanly
- test_training_lesson.py::test_pausing_and_stopping_before_the_initial_measurement_leaves_no_frame
- test_chat_tuning_runs.py::test_paused_chat_wait_observes_native_failure
- retained test_pause_callback.py::test_launched_context_preserves_zero_arg_and_dynamic_chat_health

The new focused proof file is retained outside the repository; the requested production patch contains worker.py only. Existing repository tests already guard the zero-argument compatibility and paused Qwen health behaviour. No heavy native jobs, full suites, network or owner data were used. Before freezing, current root worker bytes were rechecked against the snapshot and matched exactly.

Exact before/after and patch hashes are in deliverable-hashes.json. This fix awaits scoped independent review; no merge/deployment claim is made.
