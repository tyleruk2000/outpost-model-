"""Plan retention from observed saved-file facts without opening or changing files."""
import json
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

_RunId = Annotated[str, Field(pattern=r"^[a-f0-9]{12}$")]
_Step = Annotated[int, Field(ge=0, le=10**18 - 1)]
_Count = Annotated[int, Field(ge=0)]
_PolicyVersion = Annotated[int, Field(ge=1, le=1)]
_Limit = Annotated[int, Field(gt=0, le=2**53 - 1)]
_Version = tuple[_Count, _Count, _Count, int, int]
_Format = Literal["checkpoint", "snapshot"]
_BytesOrigin = Literal["measured", "recorded", "unknown"]
_Placement = Literal["settled", "offline", "archived", "moving", "unresolved"]
_Ownership = Literal["registered", "unregistered", "unknown_owner"]
_Availability = Literal["readable", "offline", "unresolved", "unverifiable", "unsupported"]
_Protection = Literal[
    "unregistered", "unknown_owner", "offline", "unresolved", "unverifiable", "unsupported",
    "placement_unsettled", "inventory_unmeasured", "publication_unsettled",
    "published", "latest_full", "usable_full", "continuation_unverified", "initial", "final", "operation", "browser",
]
_PlanState = Literal["keep_all", "within_limit", "protected_excess", "measurement_unavailable"]


class _Facts(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class KeepAllPolicy(_Facts):
    """Keep every saved file, including for a run created before the policy existed."""

    version: _PolicyVersion
    mode: Literal["keep_all"]


class LimitingPolicy(_Facts):
    """Use a positive retained-byte target and explicitly choose initial and final protection."""

    version: _PolicyVersion
    mode: Literal["limit_bytes"]
    limit_bytes: _Limit
    keep_initial: bool
    keep_final: bool


type Policy = KeepAllPolicy | LimitingPolicy

_policy_reader = TypeAdapter(Annotated[Policy, Field(discriminator="mode")])
_keep_all = KeepAllPolicy(version=1, mode="keep_all")


def _unique_policy_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("The retention policy has a repeated field.")
    return fields


def read_policy(raw: bytes | None) -> Policy:
    """Default to keep all for an absent sidecar. A malformed sidecar raises ValueError."""
    if raw is None:
        return _keep_all
    try:
        fields = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_policy_fields)
    except RecursionError as exc:
        raise ValueError("The retention policy is nested too deeply.") from exc
    return _policy_reader.validate_python(fields)


class SaveIdentity(_Facts):
    """Name one physical version of a saved checkpoint or snapshot in a run."""

    run_id: _RunId
    format: _Format
    step: _Step
    # A descriptor's device, inode, length, modification ns and change ns.
    version: _Version | None


class Save(_Facts):
    """Describe a listed save, with its current measurement or last recorded length."""

    source: SaveIdentity
    bytes: _Count | None
    byte_source: _BytesOrigin
    ownership: _Ownership
    availability: _Availability

    @model_validator(mode="after")
    def coherent_length(self):
        """Tie measured lengths to their exact descriptor and keep unknown sizes explicit."""
        if (self.bytes is None) != (self.byte_source == "unknown"):
            raise ValueError("A known file length must say how it was observed.")
        version = self.source.version
        if self.byte_source == "measured":
            if self.availability == "offline":
                raise ValueError("An offline save cannot have a current measurement.")
            if version is None:
                raise ValueError("A measured length needs an observed file version.")
        if version is not None and self.bytes is not None and self.bytes != version[2]:
            raise ValueError("The saved file's length must match its version.")
        return self


class Inventory(_Facts):
    """Facts from one run, including current active work and selection protections.

    Use published=None for idle preview and confirmation. An automatic post-save
    caller must supply the exact publication and establish that it is current and settled.
    """

    run_id: _RunId
    saves: tuple[Save, ...]
    placement: _Placement = "settled"
    published: SaveIdentity | None = None
    usable_full: SaveIdentity | None = None
    finished_step: Annotated[int, Field(gt=0, le=10**18 - 1)] | None = None
    operations: tuple[SaveIdentity, ...] = ()
    browser_selections: tuple[SaveIdentity, ...] = ()

    @model_validator(mode="after")
    def coherent_sources(self):
        """Require one run and distinct inventory entries, with version-qualified references."""
        sources = {save.source for save in self.saves}
        if len(sources) != len(self.saves) or any(ref.run_id != self.run_id for ref in sources):
            raise ValueError("A run's inventory must list its own saves once each.")
        if self.placement == "offline" and any(save.byte_source == "measured" for save in self.saves):
            raise ValueError("An offline placement cannot have current measurements.")
        pins = [*self.operations, *self.browser_selections]
        pins.extend(ref for ref in (self.published, self.usable_full) if ref is not None)
        if any(ref.run_id != self.run_id or ref.version is None for ref in pins):
            raise ValueError("A protection reference must name an exact version in this run.")
        if self.usable_full is not None and self.usable_full.format != "checkpoint":
            raise ValueError("Only a full checkpoint can provide continuation evidence.")
        return self


@dataclass(frozen=True)
class ByteTotals:
    """Add file lengths without mixing measurements with offline records or unknown sizes."""

    measured_bytes: int
    recorded_bytes: int
    recorded_files: int
    unknown_files: int

    @property
    def exact_bytes(self) -> int | None:
        """Give the current total when all of the counted files were measured."""
        return None if self.recorded_files or self.unknown_files else self.measured_bytes


@dataclass(frozen=True)
class SaveDecision:
    """One save's management eligibility, reasons for protection and proposed disposition."""

    save: Save
    eligible: bool
    reasons: tuple[_Protection, ...]
    remove: bool


@dataclass(frozen=True)
class RetentionPlan:
    """A read-only preview of retained and removable bytes for the observed inventory."""

    policy: Policy
    placement: _Placement
    state: _PlanState
    entries: tuple[SaveDecision, ...]
    held: ByteTotals
    eligible: ByteTotals
    protected: ByteTotals
    retained: ByteTotals
    removable: ByteTotals
    protected_excess_bytes: int | None


def _totals(saves) -> ByteTotals:
    measured = recorded = last_known = unknown = 0
    for save in saves:
        if save.byte_source == "measured":
            measured += save.bytes
        elif save.byte_source == "recorded":
            recorded += save.bytes
            last_known += 1
        else:
            unknown += 1
    return ByteTotals(measured, recorded, last_known, unknown)


def _rank(save: Save):
    source = save.source
    return -source.step, source.format != "checkpoint", source.version or ()


def _eligible(save: Save) -> bool:
    return save.ownership == "registered" and save.availability == "readable" and save.byte_source == "measured"


def plan_retention(inventory: Inventory, policy: Policy = _keep_all) -> RetentionPlan:
    """Propose dispositions by actual file length, with zero authority to remove files."""
    ranked = sorted(inventory.saves, key=_rank)
    held = _totals(ranked)
    current = {save.source: save for save in ranked}
    full = next((save for save in ranked if save.source.format == "checkpoint"), None)
    usable = current.get(inventory.usable_full)
    # Preserve all full checkpoints whenever there is doubt about the newest full. As
    # `retention_retire.Approval` requires, the keeper must be no newer than the
    # publication, and only a full checkpoint at an earlier step than the keeper can go.
    safe_full_eviction = (
        full is not None and full == usable and full.byte_source == "measured" and full.availability == "readable"
        and (inventory.published is None or usable.source.step <= inventory.published.step)
    )
    published = current.get(inventory.published)
    placement_ready = inventory.placement == "settled"
    publication_ready = inventory.published is None or (published is not None and _eligible(published))
    operations = set(inventory.operations)
    browser = set(inventory.browser_selections)

    protected: dict[SaveIdentity, tuple[_Protection, ...]] = {}
    for save in ranked:
        ref = save.source
        reasons: list[_Protection] = []
        if save.ownership != "registered":
            reasons.append(save.ownership)
        if save.availability != "readable":
            reasons.append(save.availability)
        if not placement_ready:
            reasons.append("placement_unsettled")
        if held.exact_bytes is None:
            reasons.append("inventory_unmeasured")
        if not publication_ready:
            reasons.append("publication_unsettled")
        if ref == inventory.published:
            reasons.append("published")
        if save == full:
            reasons.append("latest_full")
        if save == usable:
            reasons.append("usable_full")
        if ref.format == "checkpoint" and (
                not safe_full_eviction or (save != usable and ref.step >= usable.source.step)):
            reasons.append("continuation_unverified")
        # The starting save is always kept, whatever `keep_initial` says (decided 18
        # December 2026): the teaching views read it, and `retention_retire.Approval`
        # refuses step 0 in either format, so offering it would name a file apply
        # can never remove. `keep_initial` is still read, so older policy files load.
        if ref.step == 0:
            reasons.append("initial")
        if isinstance(policy, LimitingPolicy):
            if policy.keep_final and ref.format == "checkpoint" and ref.step == inventory.finished_step:
                reasons.append("final")
        if ref in operations:
            reasons.append("operation")
        if ref in browser:
            reasons.append("browser")
        if reasons:
            protected[ref] = tuple(reasons)

    required = _totals(current[ref] for ref in protected)
    excess = None
    if isinstance(policy, KeepAllPolicy):
        state: _PlanState = "keep_all"
        remaining = 0
    elif required.exact_bytes is None:
        state = "measurement_unavailable"
        remaining = 0
    else:
        excess = max(0, required.exact_bytes - policy.limit_bytes)
        state = "protected_excess" if excess else "within_limit"
        remaining = max(0, policy.limit_bytes - required.exact_bytes)

    decisions: list[SaveDecision] = []
    for save in ranked:
        reasons = protected.get(save.source, ())
        remove = False
        if isinstance(policy, LimitingPolicy) and not reasons:
            # Only measured, registered, readable saves can reach this branch.
            assert save.bytes is not None
            if save.bytes <= remaining:
                remaining -= save.bytes
            else:
                remove = True
        decisions.append(SaveDecision(save, _eligible(save), reasons, remove))
    return RetentionPlan(
        policy, inventory.placement, state, tuple(decisions), held, _totals(row.save for row in decisions if row.eligible),
        required, _totals(row.save for row in decisions if not row.remove), _totals(row.save for row in decisions if row.remove),
        excess,
    )
