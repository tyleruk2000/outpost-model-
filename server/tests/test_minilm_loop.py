"""Drive step boundaries independently of the process transport and disk writer."""

from types import SimpleNamespace

from modellab.training import minilm_loop


class _Steps:
    def __init__(self):
        self.steps = []

    def exchange(self, operation, step, arguments=None, **_kwargs):
        self.steps.append((operation, step))
        if operation == "update":
            return {"metrics": {
                "step": step + 1, "loss": 0.25, "learning_rate": 0.00002, "grad_norm": 1.1,
                "input_tokens": 32, "duration_seconds": 0.5, "query_ids": ["query"],
                "passage_ids": ["pas_" + "a" * 64], "gradient_parameter_tensors": 101,
                "gradient_parameter_elements": 22565376,
                "coordinate": {"parameter": "encoder.layer.5.output.dense.bias", "index": 0,
                               "before": 0.1, "gradient": 0.2, "gradient_after_clip": 0.1, "after": 0.09},
            }, "trace": None}
        return {}


def test_stop_after_replied_update_saves_only_complete_steps(monkeypatch):
    child = _Steps()
    observations = []
    saved = []
    ctx = SimpleNamespace(run=SimpleNamespace(id="1" * 12), wait_if_paused=lambda: None,
                          report=observations.append,
                          should_stop=lambda: ("update", 0) in child.steps)
    settings = SimpleNamespace(steps=4, checkpoint_interval=2, learning_rate=0.00002)
    execution = SimpleNamespace(session=child, settings=settings, checkpoint=None, step=0)
    monkeypatch.setattr(minilm_loop, "_save", lambda _ctx, _exec, step, **_kwargs: saved.append(step))
    minilm_loop.drive_minilm(ctx, execution)
    assert child.steps == [("update", 0), ("close", 1)]
    assert saved == [0, 1]
    assert [(row["type"], row["step"], row["loss"]) for row in observations] == [("run.step", 1, 0.25)]


def test_resumed_step_starts_with_next_update_and_saves_final_step(monkeypatch):
    child = _Steps()
    saved = []
    ctx = SimpleNamespace(run=SimpleNamespace(id="1" * 12), wait_if_paused=lambda: None,
                          report=lambda _row: None, should_stop=lambda: False)
    settings = SimpleNamespace(steps=4, checkpoint_interval=4, learning_rate=0.00002)
    execution = SimpleNamespace(session=child, settings=settings, checkpoint=object(), step=3)
    monkeypatch.setattr(minilm_loop, "_save", lambda _ctx, _exec, step, **_kwargs: saved.append(step))
    minilm_loop.drive_minilm(ctx, execution)
    assert saved == [4]
    assert child.steps == [("update", 3), ("close", 4)]
