"""What Continue must confirm before a run's private input is opened again.

`TrainingWorker.start` refuses an unconfirmed Continue in exactly these cases, so the
run page asks for the confirmation the server will demand instead of guessing from
the run's kind (lab-zd9). tests/test_native_fine_tuning.py checks the native case end to
end and tests/test_continue_confirmation.py the others.
"""


def continue_confirmation(kind: str, config: dict) -> dict | None:
    """{"code", "message"} when continuing needs `confirm_private`, otherwise None."""
    from modellab.datasets.provenance import private_training_warning
    from modellab.errors import LabError
    from modellab.fine_tuning import NATIVE_MARKER

    if NATIVE_MARKER in config and (warning := private_training_warning(config)):
        return {"code": warning["code"], "message": warning["message"]}
    if kind == "minilm":
        from modellab.training.minilm_input import recorded_evidence
        try:
            private = recorded_evidence(config)[1].private
        except (LabError, ValueError, TypeError, KeyError, AttributeError):
            return None  # Continue is refused for the unreadable record itself
        if private:
            return {"code": "minilm_private", "message": "The selected MiniLM inputs are private."}
    if kind == "gpt2_lora":
        from modellab.fine_tuning.gpt2_training import recorded_inputs
        try:
            private = recorded_inputs(config).effective_private
        except (LabError, ValueError, TypeError, KeyError, AttributeError):
            return None
        if private:
            return {"code": "gpt2_private", "message": "This fine-tuned GPT-2 run descends from private input."}
    return None
