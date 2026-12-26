"""Bind an isolated CPU capture to the exact checked checkpoint and training inputs."""

from contextlib import contextmanager
from threading import Lock
from weakref import WeakSet

from modellab.inspect import checkpoint
from modellab.inspect.model_debugger_frames import CapturePacket, Source, Vocabulary
from modellab.inspect.model_debugger_jobs import CaptureJobs, CompletedCapture
from modellab.inspect.model_debugger_process import capture_in_child
from modellab.inspect.model_targets import verified_capture_batch, verified_chosen_batch
from modellab.inspect.model_debugger_job_types import ChosenCaptureStart
from modellab.kinds import registry


_jobs_lock = Lock()
_jobs: WeakSet[CaptureJobs] = WeakSet()


def _forget_run(run_id: str) -> None:
    with _jobs_lock:
        services = tuple(_jobs)
    for jobs in services:
        jobs.revoke_run(run_id)


registry.on_forget(_forget_run)


def make_capture_jobs(data_dir) -> CaptureJobs:
    @contextmanager
    def admit():
        with checkpoint.capture_admission() as observe:
            def produce(request, check_stop, phase):
                pinned = request.source
                source = checkpoint.Source(pinned.run_id, checkpoint.StateRequest(
                    step=pinned.step, expected_revision=pinned.expected_revision,
                    confirm_private=pinned.confirm_private, format=pinned.format,
                ))

                def measure(manifest, inputs, archive, check_checkpoint):
                    chosen = request.chosen_window if isinstance(request, ChosenCaptureStart) else None
                    if chosen is None:
                        batch, check_dataset = verified_capture_batch(
                            data_dir, inputs, confirm_private=pinned.confirm_private, check_stop=check_stop,
                        )
                    else:
                        batch, check_dataset = verified_chosen_batch(
                            data_dir, inputs, chosen, confirm_private=pinned.confirm_private, check_stop=check_stop,
                        )
                    tokeniser = manifest.tokeniser
                    packet = CapturePacket(
                        source=Source(run_id=manifest.run_id, step=manifest.step,
                                      revision=manifest.revision, format="checkpoint"),
                        vocabulary=Vocabulary(id=tokeniser.id, type=tokeniser.type, sha256=tokeniser.sha256),
                        batch=batch, probe=request.probe, include_arithmetic=request.include_arithmetic,
                        chosen_window=chosen,
                    )

                    def check_claim():
                        check_checkpoint()
                        check_dataset()

                    check_stop()
                    phase("running")
                    # The child's start is not taken from the capture's time (lab-016).
                    with check_stop.child_start() as child_ready:
                        capture = capture_in_child(packet, archive, check_stop=check_stop, on_ready=child_ready)
                    phase("verifying")
                    check_claim()
                    check_stop()
                    return CompletedCapture(capture, check_claim, check_checkpoint.protected)

                return observe(data_dir, source, measure, check_stop=check_stop)

            yield produce

    jobs = CaptureJobs(admit)
    with _jobs_lock:
        _jobs.add(jobs)
    return jobs
