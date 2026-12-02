"""Explicit answer-model choices and bounded generation settings."""
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue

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
    """None chooses a visible provider-specific output budget during preview."""
    max_new_tokens: int | None = Field(default=None, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0, le=2)
    top_k: int | None = Field(default=None, ge=1, le=2048)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    num_ctx: int = Field(default=4096, ge=256, le=32768)


class PromptRequest(Strict):
    search_id: EvidenceId
    selected_chunk_ids: Annotated[tuple[EvidenceId, ...], Field(max_length=10),
                                 BeforeValidator(lambda value: tuple(value) if isinstance(value, list) else value)]
    model: ModelChoice
    generation: GenerationSettings = GenerationSettings()
    window_policy: Literal["require_fit", "take_suffix"] = "require_fit"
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
