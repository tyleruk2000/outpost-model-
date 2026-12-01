"""Read only the AdamW fields that can be matched to the lab's native GPT schema."""
import math
from dataclasses import dataclass
from typing import Literal

import torch

from modellab.model.gpt import GPT
from modellab.training.loop import make_optimiser

Moment = Literal["first_moment", "second_moment"]
_STATE_KEYS = {"step", "exp_avg", "exp_avg_sq"}
_OPTIONAL_FLAGS = {"maximize", "foreach", "capturable", "differentiable", "fused", "decoupled_weight_decay"}


@dataclass(frozen=True)
class Counter:
    name: str
    step: int
    group: int


@dataclass(frozen=True)
class OptimiserInfo:
    status: Literal["verified", "empty", "unavailable"]
    algorithm: Literal["AdamW"] | None
    reason: str | None = None
    states: tuple[Counter, ...] = ()
    group_learning_rates: tuple[float, ...] = ()


@dataclass(frozen=True)
class Moments:
    step: int
    first_moment: torch.Tensor
    second_moment: torch.Tensor


class InvalidState(ValueError):
    pass


def _require(condition: bool):
    if not condition:
        raise InvalidState


def _compare_group(raw: dict, expected: dict) -> float:
    _require(type(raw) is dict and set(expected) - _OPTIONAL_FLAGS <= set(raw) <= set(expected))
    identifiers = raw["params"]
    _require(type(identifiers) is list and all(type(i) is int for i in identifiers)
             and identifiers == expected["params"])
    lr = raw["lr"]
    _require(type(lr) in (float, int) and math.isfinite(lr) and lr >= 0)
    for name, value in raw.items():
        if name in {"lr", "params"}:
            continue
        wanted = expected[name]
        if name in {"weight_decay", "eps"}:
            _require(type(value) in (int, float) and value == wanted)
        elif name == "betas":
            _require(type(value) is tuple and all(type(beta) in (int, float) for beta in value) and value == wanted)
        else:
            _require(type(value) is type(wanted) and value == wanted)
    return float(lr)


def _unique_tensor(value, shape: torch.Size | tuple, addresses: set[int]) -> torch.Tensor:
    _require(type(value) is torch.Tensor and value.device.type == "cpu" and value.dtype == torch.float32
             and tuple(value.shape) == tuple(shape) and value.is_contiguous()
             and value.untyped_storage().data_ptr() not in addresses)
    addresses.add(value.untyped_storage().data_ptr())
    return value


def inspect(raw, model: GPT, weights: dict[str, torch.Tensor], checkpoint_step: int,
            learning_rate: float, weight_decay: float) -> tuple[OptimiserInfo, dict[str, Moments]]:
    """Derive the ordered parameter IDs from the same constructor as training.

    Step counters are actual saved counters. Shape and group agreement with the
    native writer establishes an inspection mapping, without restoring a session.
    """
    unavailable = OptimiserInfo("unavailable", None, "The saved optimiser state does not match the lab's AdamW layout.")
    try:
        _require(type(raw) is dict and raw.keys() == {"state", "param_groups"})
        states, groups = raw["state"], raw["param_groups"]
        _require(type(states) is dict and type(groups) is list)
        optimiser = make_optimiser(model, learning_rate, weight_decay)
        ids = optimiser.state_dict()["param_groups"]
        _require(len(groups) == len(ids))
        names = {id(parameter): name for name, parameter in model.named_parameters()}
        mapping: dict[int, tuple[str, int]] = {}
        rates = []
        for group_index, (group, expected, live) in enumerate(zip(groups, ids, optimiser.param_groups, strict=True)):
            rates.append(_compare_group(group, expected))
            for identifier, parameter in zip(expected["params"], live["params"], strict=True):
                mapping[identifier] = (names[id(parameter)], group_index)
        _require(all(type(identifier) is int and identifier in mapping for identifier in states))
        addresses = {weight.untyped_storage().data_ptr() for weight in weights.values()}
        moments = {}
        counters = []
        for identifier, (name, group_index) in mapping.items():
            if identifier not in states:
                continue
            state = states[identifier]
            _require(type(state) is dict and state.keys() == _STATE_KEYS)
            step = _unique_tensor(state["step"], (), addresses).item()
            _require(math.isfinite(step) and step.is_integer() and 1 <= step <= checkpoint_step)
            shape = weights[name].shape
            first = _unique_tensor(state["exp_avg"], shape, addresses)
            second = _unique_tensor(state["exp_avg_sq"], shape, addresses)
            counters.append(Counter(name, int(step), group_index))
            moments[name] = Moments(int(step), first, second)
    except InvalidState:
        return unavailable, {}
    return OptimiserInfo("verified" if counters else "empty", "AdamW",
                         states=tuple(counters), group_learning_rates=tuple(rates)), moments
