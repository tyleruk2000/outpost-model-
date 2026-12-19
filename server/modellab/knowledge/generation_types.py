"""Explicit answer-model choices and bounded generation settings."""
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue

from modellab.generation_limits import KNOWLEDGE_LIMITS, OLLAMA_CONTEXT

from .types import Evidence, EvidenceId, Digest, WorkError


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class NativeModel(Strict):
    kind: Literal["native"]
    run_id: str = Field(pattern=r"^[a-f0-9]{12}$")
    step: int = Field(ge=0, le=10**18 - 1)
    expected_revision: str = Field(pattern=r"^[a-f0-9]{64}$")


class OllamaModel(Strict):
    kind: Literal["ollama"]
    model: str = Field(min_length=1, max_length=256)
    digest: str = Field(min_length=1, max_length=128)


ModelChoice = Annotated[NativeModel | OllamaModel, Field(discriminator="kind")]


class GenerationSettings(Strict):
    """None chooses a visible provider-specific output budget during preview.

    The limits are `generation_limits.py KNOWLEDGE_LIMITS`: one set for both answer models.
    """
    max_new_tokens: int | None = KNOWLEDGE_LIMITS.max_new_tokens.field()
    temperature: float = KNOWLEDGE_LIMITS.temperature.field()
    top_k: int | None = KNOWLEDGE_LIMITS.top_k.field()
    seed: int = KNOWLEDGE_LIMITS.seed.field()
    num_ctx: int = OLLAMA_CONTEXT.field()


class PromptRequest(Strict):
    search_id: EvidenceId
    selected_chunk_ids: Annotated[tuple[EvidenceId, ...], Field(max_length=10),
                                 BeforeValidator(lambda value: tuple(value) if isinstance(value, list) else value)]
    model: ModelChoice
    generation: GenerationSettings = GenerationSettings()
    window_policy: Literal["require_fit", "take_suffix"] = "require_fit"
    # True when the person left the policy at its default: a lab GPT whose context cannot
    # hold the input then keeps the newest tokens, and the preview says so (native.py).
    allow_policy_fallback: bool = False
    mode: Literal["with_without", "model_only"] = "with_without"
    confirm_private: bool = False


class CompareRequest(PromptRequest):
    expected_prompt_digest: Digest


class Comparison(Evidence):
    """A frozen attempt; terminal failure is evidence, never invented completion."""
    collection = "comparisons"
    snapshot_id: EvidenceId
    search_id: EvidenceId
    state: Literal["complete", "cancelled", "failed"]
    created_at: str
    preview: dict[str, JsonValue]
    arms: tuple[dict[str, JsonValue], ...]
    error: WorkError | None = None
    measurements: dict[str, float] = Field(default_factory=dict)

    def summary_fields(self) -> dict:
        model = self.preview.get("model")
        return {"snapshot_id": self.snapshot_id, "search_id": self.search_id,
                "state": self.state, "created_at": self.created_at,
                "model_kind": model.get("kind") if isinstance(model, dict) else None,
                "mode": self.preview.get("mode")}
