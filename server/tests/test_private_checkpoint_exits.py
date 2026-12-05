"""Encoder and MiniLM checkpoints hold a copy of their corpus text (embedding_input
checkpoint_estimate). The only ways a saved encoder leaves the lab's data folder are
checked here: the chat APIs never open one, because neither kind generates text."""
from types import SimpleNamespace

from modellab.kinds import registry
from modellab.openai.routes import _generates


def test_the_chat_apis_never_open_an_encoder_or_minilm_checkpoint():
    registry.register_builtin()
    for kind in ("embedding", "minilm"):
        assert "generate" not in registry.get(kind).capabilities
        assert _generates(SimpleNamespace(kind=kind)) is False
