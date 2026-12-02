"""A typed stop boundary inside the native worker. Only this path publishes tiny steps."""
import time

from modellab.inspect import checkpoint_decode
from modellab.tiny import capture, journal
from modellab.training.loop import batch_starts, check_finite, get_batch, save_checkpoint, training_step
from modellab.training.schedule import lr_at


def settle_checkpoint(store, run_id, directory, op, step, source, trace):
    revision, size = journal.revision(store, run_id, step)
    capture_digest = None
    if trace is not None:
        trace.update(version=1, run_id=run_id, step=step, source_revision=source, revision=revision)
        raw = journal.encoded(trace)
        if len(raw) > journal.TRACE_LIMIT:
            raise journal.problem("The trace exceeds the 1 MiB capture limit.")
        journal.publish(directory, f"trace-{step}.json", raw)
        capture_digest = journal.digest(raw)
    status = "captured" if capture_digest else "missing_trace" if op.capture else "checkpoint_only"
    receipt = {"request": op.request, "step": step, "source_revision": source, "revision": revision,
               "checkpoint_bytes": size, "trace_sha256": capture_digest, "status": status}
    journal.publish(directory, f"step-{step}.json", journal.encoded(receipt))
    return receipt


def reconcile(store, run, directory, op, *, stopped=False):
    """Identify each advanced checkpoint even if the worker died before its trace or manifest."""
    completed, revision = op.source, op.revision
    receipts = []
    for step in range(op.source + 1, op.target + 1):
        if step not in run.checkpoints:
            break
        receipt = journal.step_receipt(directory, step)
        with journal.folder(store, run.id, child="checkpoints") as saved:
            raw = journal.read(saved, f"step_{step}.pt", journal.CHECKPOINT_LIMIT)
        if raw is None or checkpoint_decode.metadata(raw).metadata.get("tiny_operation") != op.stamp(step):
            raise journal.problem("The published checkpoint does not identify the pending operation.")
        if receipt is None:
            trace = journal.read(directory, f"trace-{step}.json", journal.TRACE_LIMIT)
            if trace is None:
                receipt = settle_checkpoint(store, run.id, directory, op, step, revision, None)
            else:
                import json
                evidence = json.loads(trace)
                if (evidence.get("revision"), evidence.get("source_revision"), evidence.get("run_id"),
                        evidence.get("step")) != (journal.digest(raw), revision, run.id, step):
                    raise journal.problem("The pending trace does not match its checkpoint.")
                receipt = {"request": op.request, "step": step, "source_revision": revision,
                           "revision": journal.digest(raw), "checkpoint_bytes": len(raw),
                           "trace_sha256": journal.digest(trace), "status": "captured"}
                journal.publish(directory, f"step-{step}.json", journal.encoded(receipt))
        if (receipt["revision"] != journal.digest(raw) or receipt["source_revision"] != revision
                or receipt["request"] != op.request):
            raise journal.problem("The step receipt and its saved weights disagree.")
        completed, revision = step, receipt["revision"]
        receipts.append(receipt)
    if any(step > completed for step in run.checkpoints):
        raise journal.problem("The saved steps are not a continuous sequence.")
    if completed == op.source and not stopped:
        raise journal.problem("The operation was interrupted before a result could be verified. Further updates are blocked.")
    state = "stopped" if completed < op.target else "complete"
    if any(receipt["status"] == "missing_trace" for receipt in receipts):
        state = "missing_trace"
    return journal.finish(directory, op, state, completed, revision)


def train(ctx, state):
    op = ctx.tiny_operation
    config = ctx.run.config
    if (ctx.resume_step if ctx.resume_step is not None else -1) != op.source or op.target > config["steps"]:
        raise journal.problem("The worker's source step differs from the journal.")
    with journal.folder(ctx.store, ctx.run.id) as directory:
        revision = op.revision
        if op.source >= 0 and journal.revision(ctx.store, ctx.run.id, op.source)[0] != revision:
            raise journal.problem("The worker's source checkpoint has changed.")
        state.model.train()
        for step in range(op.source + 1, op.target + 1):
            ctx.wait_if_paused()
            if ctx.should_stop():
                break
            journal.release_step(directory, op)
            trace = None
            if step == 0:
                trace = capture.initial(state.model)
                # The fixed dictionary already exists; no model forward or update
                # is needed to label its initial embedding rows truthfully.
                trace["vocabulary"] = [ctx.tokeniser.token_text(i) for i in range(ctx.tokeniser.vocab_size)]
            else:
                started = time.perf_counter()
                starts = batch_starts(len(ctx.train_ids), 1, 16, state.generator)
                x, y = get_batch(ctx.train_ids, 1, 16, state.generator, starts)
                lr = lr_at(step, base_lr=config["learning_rate"], warmup_steps=config["warmup_steps"], total_steps=config["steps"])
                if op.capture:
                    trace = capture.update(state, x, y, lr, config["grad_clip"], step, ctx.tokeniser, int(starts[0]))
                    loss, norm = trace["loss"], trace["grad_norm"]
                else:
                    loss, norm = training_step(state.model, state.optimiser, x, y, lr, config["grad_clip"])
                    check_finite(loss, norm, step)
                duration = time.perf_counter() - started
            save_checkpoint(ctx, state.model, state.optimiser, state.generator, step)
            if step:
                ctx.report({"type": "run.step", "run_id": ctx.run.id, "step": step, "loss": loss,
                            "lr": lr, "grad_norm": norm, "grad_clip": config["grad_clip"], "input_tokens": x.numel(),
                            "step_duration_s": duration, "tokens_per_s": x.numel() / duration})
            receipt = settle_checkpoint(ctx.store, ctx.run.id, directory, op, step, revision, trace)
            revision = receipt["revision"]
        latest = ctx.store.get(ctx.run.id, measure=False)
        completed = latest.checkpoints[-1] if latest.checkpoints else -1
        journal.finish(directory, op, "complete" if completed == op.target else "stopped", completed, revision)
        ctx.tiny_boundary_reached = completed < config["steps"]
