"""What Continue must confirm before a run's private input is opened again.

`TrainingWorker.start` calls `continue_confirmation` itself and refuses an unconfirmed
Continue through `require_continue_confirmation`, so the run page is told exactly the
confirmation the server will demand instead of guessing from the run's kind, and the
two cannot drift apart (lab-zd9). tests/test_native_fine_tuning.py checks the native case end to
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


def require_continue_confirmation(needed: dict | None, confirm_private: bool) -> None:
    """Refuse an unconfirmed Continue that `continue_confirmation` said needs confirming,
    with the error each kind has always given."""
    from modellab.errors import LabError

    if needed is None or confirm_private:
        return
    if needed["code"] == "gpt2_private":
        raise PermissionError("Private descendant requires explicit acknowledgement")
    if needed["code"] == "minilm_private":
        from modellab.training.minilm_input import require_private_confirmation
        require_private_confirmation(True, confirm_private)
    error = LabError(needed["code"], needed["message"], "Set confirm_private to true to continue with this model.",
                     status=403)
    error.param = "confirm_private"  # as require_private_training_confirmation names the field
    raise error
