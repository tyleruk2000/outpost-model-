"""The weight-update measurement on Apple's graphics processor (MPS): its arithmetic,
the rounding error bound it is checked against, its memory budget and its refusals.

The bound tests run on CPU tensors everywhere (the pieces, padding and segments) and on
MPS where it exists: only the MPS run tests the MPS kernels' rounding. MPS tests skip
with `needs_mps`'s reason elsewhere (GitHub's Linux runner).
"""

import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from conftest import TINY_RUN_CONFIG
from prerequisites import needs_mps

from modellab.errors import LabError
from modellab.training import timing, weight_updates
from modellab.training.loop import clip_gradients, compute_gradients, prepare_gpt_state, training_step
from modellab.training.weight_updates import (
    MPS_CHANGE_CEILING,
    MPS_CHANGE_FLOOR,
    MPS_GROUP_VALUES,
    WeightUpdateMeasurement,
    MPS_HEAP_BYTES,
    MPS_RELATIVE_BOUND,
    MPS_SEGMENT_VALUES,
    MPS_SMALL_HEAP_BYTES,
    UPDATE_BUFFER_LIMIT,
    _group_norm_fp32,
    _plan_pieces,
    mps_error_bound,
    weight_update_budget,
    weight_update_bytes,
)


def test_the_bound_is_derived_from_the_group_size():
    assert MPS_RELATIVE_BOUND == ((1 + 2**-24) ** (MPS_GROUP_VALUES + 2) - 1) / 2 + 2**-50
    assert 3.0e-5 < MPS_RELATIVE_BOUND < 3.1e-5
    assert mps_error_bound(2.0, 16) == MPS_RELATIVE_BOUND * 2.0 + 4 * 2**-62


SCOPE_FIXTURE = (Path(__file__).resolve().parents[2] / "web" / "src" / "features" / "microscope" / "metrics"
                 / "fixtures" / "weightUpdateScope.json")


def test_the_web_scope_fixture_holds_the_servers_figures():
    """The Microscope's words for MPS readings (the group size, the 0.0031% bound, the
    smallest and largest changes) come from this file, written from the server's constants.
    Rewrite it with MODELLAB_WRITE_WEIGHT_UPDATE_SCOPE=1."""
    scope = {
        "mps_group_values": MPS_GROUP_VALUES,
        "mps_relative_bound": float(f"{MPS_RELATIVE_BOUND:.4g}"),
        "mps_change_floor": float(f"{MPS_CHANGE_FLOOR:.3g}"),
        "mps_change_ceiling": float(f"{MPS_CHANGE_CEILING:.3g}"),
    }
    assert scope == {"mps_group_values": 1024, "mps_relative_bound": 3.058e-05, "mps_change_floor": 1.08e-19,
                     "mps_change_ceiling": 1.84e19}
    if os.environ.get("MODELLAB_WRITE_WEIGHT_UPDATE_SCOPE") == "1":
        SCOPE_FIXTURE.parent.mkdir(exist_ok=True)
        SCOPE_FIXTURE.write_text(json.dumps(scope, indent=1) + "\n", encoding="utf-8")
    assert json.loads(SCOPE_FIXTURE.read_text(encoding="utf-8")) == scope


def test_pieces_cover_every_value_once_and_split_across_segments():
    sizes = [3, 2**21 + 5, 1024]
    lengths, pieces = _plan_pieces(sizes)
    assert sum(lengths) % MPS_GROUP_VALUES == 0 and all(n <= MPS_SEGMENT_VALUES for n in lengths)
    assert all(n % MPS_GROUP_VALUES == 0 for n in lengths)
    assert sum(lengths) == -(-sum(sizes) // MPS_GROUP_VALUES) * MPS_GROUP_VALUES
    assert sum(end - start for _, start, end, _, _ in pieces) == 3 + 2**21 + 5 + 1024
    assert any(index == 1 and segment == 1 for index, _, _, segment, _ in pieces)
    # Each array is covered from 0 to its end without a gap, and the pieces fill the
    # segments in order, so the values a piece takes are its own and nobody else's.
    for index, size in enumerate(sizes):
        own = [(start, end) for i, start, end, _, _ in pieces if i == index]
        assert own[0][0] == 0 and own[-1][1] == size
        assert all(a[1] == b[0] for a, b in zip(own, own[1:]))
    position = 0
    for _, start, end, segment, offset in pieces:
        assert segment * MPS_SEGMENT_VALUES + offset == position
        assert offset + end - start <= lengths[segment]
        position += end - start


def _arrays(sizes, generator, scale=1.0):
    return [(torch.randn(n, generator=generator, dtype=torch.float64) * scale).float() for n in sizes]


def adversarial(case: str) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Before and after values (FP32 CPU tensors, one per parameter), seeded."""
    generator = torch.Generator().manual_seed(7)
    if case == "wide_magnitudes":
        before = [torch.cat([_arrays([700], generator, scale)[0] for scale in (1e-12, 1e-6, 1.0, 1e3)])]
        after = [b + _arrays([b.numel()], generator)[0] * b.abs().double().clamp_min(1e-30).float() * 1e-3 for b in before]
        return before, after
    if case == "sign_changes":
        before = _arrays([1500, 900], generator)
        return before, [-b for b in before]
    if case == "one_large_then_many_small":
        # The summation's hard case (design review): squares 1 and 1,023 x 2**-24 in one group.
        after = torch.full((MPS_GROUP_VALUES,), 2**-12, dtype=torch.float32)
        after[0] = 1.0
        return [torch.zeros(MPS_GROUP_VALUES)], [after]
    if case == "below_the_square_floor":
        # Differences under 2**-63: their squares are below FP32's smallest normal number.
        before = [torch.zeros(3000)]
        after = [torch.rand(3000, generator=generator).float() * 2**-64 + 2**-70]
        return before, after
    if case == "stored_subnormals":
        before = [torch.full((2000,), 1e-41)]
        after = [torch.full((2000,), 3e-40)]
        after[0][::7] = 1e-41
        return before, after
    if case == "not_a_multiple_of_1024":
        before = _arrays([3, 1000, 77, 1025], generator)
        return before, [b + _arrays([b.numel()], generator, 1e-3)[0] for b in before]
    if case == "spans_two_segments":
        before = _arrays([1000, 2**21 + 5, 3], generator)
        return before, [b + _arrays([b.numel()], generator, 1e-4)[0] for b in before]
    raise ValueError(case)


def run_group_norm(before: list[torch.Tensor], after: list[torch.Tensor], device: str = "cpu") -> float | None:
    """Fill zeroed segments with the before values on `device`, then measure against `after`."""
    lengths, pieces = _plan_pieces([b.numel() for b in before])
    segments = [torch.zeros(n, dtype=torch.float32, device=device) for n in lengths]
    partials = torch.empty(sum(lengths) // MPS_GROUP_VALUES, dtype=torch.float32, device=device)
    on_device = [a.to(device) for a in after]
    for index, start, end, segment, offset in pieces:
        segments[segment][offset:offset + end - start].copy_(before[index][start:end].to(device))
    return _group_norm_fp32(on_device, segments, partials, pieces)


def reference_norm(before, after) -> float:
    return math.sqrt(math.fsum(float(x) for b, a in zip(before, after) for x in (a.double() - b.double()) ** 2))


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=needs_mps)])
@pytest.mark.parametrize("case", ["wide_magnitudes", "sign_changes", "one_large_then_many_small",
                                  "below_the_square_floor", "stored_subnormals",
                                  "not_a_multiple_of_1024", "spans_two_segments"])
def test_mps_group_norm_stays_within_the_bound(device, case):
    before, after = adversarial(case)
    norm = run_group_norm(before, after, device)
    reference = reference_norm(before, after)
    assert norm is not None and reference > 0
    assert abs(norm - reference) <= mps_error_bound(reference, sum(t.numel() for t in before))


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=needs_mps)])
def test_each_group_of_1024_is_summed_alone_and_the_groups_in_fp64(device):
    """The bound test cannot see the grouping: real kernels sum far inside the worst case,
    so a whole segment summed as one group, or the group sums added in FP32, still pass it
    (reviewer's mutations, 29 December 2026). Here each group holds one change, so every
    group sum is exact in FP32 and only an FP64 sum of separate groups gives the exact
    1 + 3 x 2**-26, which FP32 cannot hold. One of the changes sits in the second segment."""
    positions = [0, MPS_GROUP_VALUES, 5 * MPS_GROUP_VALUES + 17, MPS_SEGMENT_VALUES + 3]
    after = torch.zeros(MPS_SEGMENT_VALUES + MPS_GROUP_VALUES)
    after[positions[0]] = 1.0
    for position in positions[1:]:
        after[position] = 2**-13
    norm = run_group_norm([torch.zeros_like(after)], [after], device)
    assert norm == math.sqrt(1 + 3 * 2**-26)


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=needs_mps)])
def test_an_unchanged_model_gives_exactly_zero_and_non_finite_gives_none(device):
    before, _ = adversarial("not_a_multiple_of_1024")
    assert run_group_norm(before, [b.clone() for b in before], device) == 0.0
    for bad in (float("inf"), float("nan"), 1e20):
        after = [b.clone() for b in before]
        after[1][10] = bad
        assert run_group_norm(before, after, device) is None


@needs_mps
def test_mps_arithmetic_is_as_the_bound_assumes():
    """The bound assumes MPS rounds each FP32 operation to nearest and flushes subnormal
    arithmetic as measured in the design review; this fails if PyTorch or macOS changes that."""
    def mps(*values):
        return torch.tensor(values, dtype=torch.float32, device="mps")

    def read(tensor):
        return tensor.cpu().tolist()

    # Round to nearest, ties to even (not truncation), for addition, subtraction and multiplication.
    assert read(mps(1.0) + mps(2**-24 + 2**-47)) == [1 + 2**-23]
    assert read(mps(1.0) + mps(2**-24)) == [1.0]
    assert read(mps(1.0) - mps(2**-25 + 2**-48)) == [1 - 2**-24]
    assert read(mps(1 + 2**-12) * mps(1 + 2**-12 + 2**-23)) == [1 + 2**-11 + 2**-22]
    values = torch.randn(4096, generator=torch.Generator().manual_seed(3))
    squared = values.to("mps")
    squared.square_()
    assert torch.equal(squared.cpu(), values.square())
    # Subnormal arithmetic is flushed to zero; stored subnormals survive a copy.
    assert read(mps(1.5 * 2**-126) - mps(2**-126)) == [0.0]
    assert read(mps(0.99 * 2**-63).square()) == [0.0]
    assert read(mps(2**-63).square()) == [2**-126]
    stored = torch.tensor([1e-41], dtype=torch.float32)
    assert torch.equal(stored.to("mps").cpu(), stored)
    # A NaN in one group among 64 makes that group's partial, and so the sum, NaN.
    groups = torch.rand(64 * MPS_GROUP_VALUES, device="mps")
    groups[5000] = float("nan")
    partials = torch.sum(groups.view(-1, MPS_GROUP_VALUES), dim=1).cpu()
    assert int(partials.isnan().sum()) == 1
    assert math.isnan(math.fsum(partials.tolist()))


@pytest.mark.parametrize("values, groups", [(1, 1), (1024, 1), (1025, 2), (2**21, 2048), (2**21 + 1, 2049)])
def test_budget_on_mps_counts_padding_partials_host_and_heaps(values, groups):
    segments = -(-groups * 1024 // 2**21)
    expected = {
        "before_copy_bytes": 4 * 1024 * groups, "scratch_bytes": 4 * groups,
        "host_scratch_bytes": 36 * groups, "allocator_allowance_bytes": segments * 32 * 2**20 + 8 * 2**20}
    assert weight_update_budget(values, "mps") == expected
    assert weight_update_bytes(values, "mps") == expected


def test_mps_budget_admits_the_64_mib_edge_and_refuses_one_group_more():
    largest = 16_368 * MPS_GROUP_VALUES
    admitted = weight_update_budget(largest, "mps")
    assert admitted["before_copy_bytes"] + admitted["scratch_bytes"] <= UPDATE_BUFFER_LIMIT
    for refused in (largest + 1, largest + MPS_GROUP_VALUES):
        with pytest.raises(LabError) as raised:
            weight_update_budget(refused, "mps")
        assert raised.value.code == "weight_update_budget" and "64 MiB" in str(raised.value)
    # The estimate's figures never refuse: they describe what admission would refuse.
    assert weight_update_bytes(largest + 1, "mps")["before_copy_bytes"] == 4 * 1024 * 16_369


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "xpu", "meta"])
def test_cuda_and_unknown_devices_are_refused_with_the_stated_words(device):
    with pytest.raises(LabError) as raised:
        weight_update_budget(1000, device)
    error = raised.value
    assert error.code == "weight_update_device" and error.status == 422
    assert str(error).startswith("Measuring weight updates has been checked on the CPU and on Apple's "
                                 "graphics processor (MPS) only.")
    assert ("It has not been checked on an NVIDIA graphics processor (CUDA)." in str(error)) == device.startswith("cuda")
    assert error.hint == "Choose cpu or mps, or switch off Measure weight updates."
    # Estimates describe the CPU's arrays for a device admission refuses.
    assert weight_update_bytes(1000, device) == weight_update_budget(1000, "cpu")


def test_cpu_budget_is_unchanged():
    assert weight_update_budget(104_192, "cpu") == {"before_copy_bytes": 416_768, "scratch_bytes": 65_536}
    assert weight_update_bytes(104_192, "cpu") == {"before_copy_bytes": 416_768, "scratch_bytes": 65_536}


def test_the_allocator_constants_the_allowance_relies_on():
    """The allowance (one 32 MiB heap per segment, one 8 MiB heap for the partials) is read
    from PyTorch's MPS allocator; this fails if a new PyTorch changes the constants."""
    header = Path(torch.__file__).parent / "include" / "ATen" / "mps" / "MPSAllocator.h"
    if not header.is_file():
        pytest.skip(f"needs PyTorch's MPS allocator header, which this build does not ship ({header})")
    text = header.read_text()
    for constant in ("kMaxSmallAlloc = MB(1)", "kMinLargeAlloc = MB(10)", "kSmallHeap = MB(8)", "kLargeHeap = MB(32)"):
        assert constant in text, constant
    assert MPS_HEAP_BYTES == 32 * 2**20 and MPS_SMALL_HEAP_BYTES == 8 * 2**20
    # Each segment is a "large" allocation below kMinLargeAlloc; the partials at the cap a "small" one.
    assert 2**20 < MPS_SEGMENT_VALUES * 4 < 10 * 2**20
    assert 4 * (UPDATE_BUFFER_LIMIT // (4 * MPS_GROUP_VALUES)) <= 2**20


# The measurement class on a real model's optimiser.

def test_construction_on_an_unsupported_device_is_refused():
    optimiser = torch.optim.AdamW([torch.nn.Parameter(torch.ones(3))])
    for device in ("cuda", "cuda:0", "xpu"):
        with pytest.raises(LabError) as raised:
            WeightUpdateMeasurement(optimiser, device)
        assert raised.value.code == "weight_update_device"
    # Parameters on another device than the run's are a layout the measurement refuses.
    with pytest.raises(LabError) as raised:
        WeightUpdateMeasurement(optimiser, "mps")
    assert raised.value.code == "weight_update_layout"


def test_the_cpu_measurement_times_its_two_halves_inside_its_own_phase():
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    optimiser = torch.optim.AdamW([parameter], lr=0.1)
    entered = []

    @contextmanager
    def measure(phase):
        entered.append(phase)
        yield

    measurement = WeightUpdateMeasurement(optimiser, "cpu", measure=measure)
    parameter.grad = torch.tensor([0.5, 0.5])
    measurement.before_update()
    optimiser.step()
    measurement.after_update()
    assert entered == ["weight_measurement", "weight_measurement"]
    assert measurement.device == "cpu"
    assert measurement.copy_seconds > 0 and measurement.compare_seconds > 0
    assert measurement.seconds == measurement.copy_seconds + measurement.compare_seconds
    assert measurement.norm > 0


def tiny_mps_state():
    config = {**TINY_RUN_CONFIG, "device": "mps", "n_layer": 1, "n_embd": 32, "block_size": 16, "batch_size": 4,
              "tie_weights": True}
    state = prepare_gpt_state(config, 64, "mps")
    batch = torch.randint(0, 64, (4, 17), generator=torch.Generator().manual_seed(1))
    return state, batch[:, :-1].to("mps"), batch[:, 1:].to("mps")


def _gradients(state, inputs, targets):
    compute_gradients(state.model, state.optimiser, inputs, targets)
    clip_gradients(state.model, 1.0)


@needs_mps
def test_mps_zero_learning_rate_and_dormant_parameters_give_zero():
    live = torch.nn.Parameter(torch.tensor([1.0, -2.0], device="mps"))
    dormant = torch.nn.Parameter(torch.tensor([3.0], device="mps"))
    optimiser = torch.optim.AdamW([live, dormant], lr=0.0, weight_decay=0.1)
    measurement = WeightUpdateMeasurement(optimiser, "mps")
    live.grad = torch.tensor([0.125, -0.25], device="mps")
    measurement.before_update()
    optimiser.step()
    measurement.after_update()
    assert measurement.norm == 0 and measurement.device == "mps"
    # A real model at learning rate 0: every update is exactly zero, twice running.
    state, inputs, targets = tiny_mps_state()
    for group in state.optimiser.param_groups:
        group["lr"] = 0.0
    measurement = WeightUpdateMeasurement(state.optimiser, "mps")
    for _ in range(2):
        _gradients(state, inputs, targets)
        measurement.before_update()
        state.optimiser.step()
        measurement.after_update()
        assert measurement.norm == 0


@needs_mps
def test_mps_padding_is_zero_where_the_allocator_held_other_values():
    """The padding after the last weight is never written, so it must be allocated as zeros:
    here the allocator is first given a block full of NaN to reuse (with `torch.empty` in
    place of `torch.zeros` the reading came out unavailable; reviewer, 29 December 2026)."""
    dirty = torch.full((2 * MPS_GROUP_VALUES,), float("nan"), device="mps")
    torch.mps.synchronize()
    del dirty
    parameter = torch.nn.Parameter(torch.ones(1500, device="mps"))
    measurement = WeightUpdateMeasurement(torch.optim.AdamW([parameter]), "mps")
    measurement.before_update()
    with torch.no_grad():
        parameter.add_(1.0)
    measurement.after_update()
    assert measurement.norm == math.sqrt(1500)


@needs_mps
def test_mps_non_finite_is_unavailable():
    parameter = torch.nn.Parameter(torch.zeros(3000, device="mps"))
    optimiser = torch.optim.AdamW([parameter])
    measurement = WeightUpdateMeasurement(optimiser, "mps")
    for bad in (float("inf"), float("nan"), 1e20):
        measurement.before_update()
        with torch.no_grad():
            parameter[2500] = bad
        measurement.after_update()
        assert measurement.norm is None
        with torch.no_grad():
            parameter.zero_()


def _state_tensors(state):
    tensors = {}
    for index, parameter in enumerate(state.model.parameters()):
        tensors[f"parameter {index}"] = parameter
        if parameter.grad is not None:
            tensors[f"grad {index}"] = parameter.grad
        for key, value in state.optimiser.state.get(parameter, {}).items():
            if isinstance(value, torch.Tensor):
                tensors[f"{key} {index}"] = value
    return tensors


def _snapshot(state):
    tensors = _state_tensors(state)
    return ({name: tensor.detach().cpu().clone() for name, tensor in tensors.items()},
            {name: (tensor._version, tensor.data_ptr()) for name, tensor in tensors.items()},
            torch.get_rng_state(), torch.mps.get_rng_state(), state.generator.get_state())


def _assert_same(first, second):
    values, identities, cpu_rng, mps_rng, generator = first
    assert values.keys() == second[0].keys()
    assert all(torch.equal(values[name], second[0][name]) for name in values), "a training value changed"
    assert identities == second[1], "a training tensor was written in place or replaced"
    assert torch.equal(cpu_rng, second[2]) and torch.equal(mps_rng, second[3]) and torch.equal(generator, second[4])


@needs_mps
def test_mps_measurement_changes_no_training_state():
    state, inputs, targets = tiny_mps_state()
    measurement = WeightUpdateMeasurement(state.optimiser, "mps")
    for _ in range(2):  # the second update has AdamW moments and step counts to check
        _gradients(state, inputs, targets)
        start = _snapshot(state)
        measurement.before_update()
        _assert_same(start, _snapshot(state))
        state.optimiser.step()
        stepped = _snapshot(state)
        measurement.after_update()
        _assert_same(stepped, _snapshot(state))
        assert measurement.norm > 0
    assert any(name.startswith("step ") for name in stepped[0])


class _CrossDeviceLog(TorchDispatchMode):
    """Every operation whose tensors are on more than one device, and every read of one
    value from a tensor that is not on the CPU (`.item()`, `float()`), which the
    two-device rule does not see."""

    def __init__(self):
        super().__init__()
        self.moves = []
        self.reads = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        tensors = []

        def walk(item):
            if isinstance(item, torch.Tensor):
                tensors.append(item)
            elif isinstance(item, (list, tuple)):
                for inner in item:
                    walk(inner)

        walk(args)
        walk(list(kwargs.values()))
        if func is torch.ops.aten._local_scalar_dense.default and any(t.device.type != "cpu" for t in tensors):
            self.reads.append(str(func))
        walk(result)
        if len({t.device.type for t in tensors}) > 1:
            moved = [t for t in tensors if t.device.type == "cpu"]
            self.moves.append((str(func), sum(t.numel() * t.element_size() for t in moved)))
        return result


@needs_mps
def test_mps_measurement_moves_only_the_partials():
    state, inputs, targets = tiny_mps_state()
    measurement = WeightUpdateMeasurement(state.optimiser, "mps")
    values = sum(p.numel() for p in {id(p): p for g in state.optimiser.param_groups for p in g["params"]}.values())
    groups = -(-values // MPS_GROUP_VALUES)
    _gradients(state, inputs, targets)
    with _CrossDeviceLog() as before:
        measurement.before_update()
    state.optimiser.step()
    with _CrossDeviceLog() as after:
        measurement.after_update()
    assert before.moves == [] and before.reads == []
    assert after.moves == [("aten._to_copy.default", 4 * groups)]
    assert after.reads == []


@needs_mps
def test_mps_budget_is_checked_before_allocating(monkeypatch):
    parameter = torch.nn.Parameter(torch.zeros(5000, device="mps"))
    optimiser = torch.optim.AdamW([parameter])
    monkeypatch.setattr(weight_updates, "UPDATE_BUFFER_LIMIT", 4096)

    def must_not_allocate(*args, **kwargs):
        pytest.fail("The measurement allocated before its budget was checked.")

    monkeypatch.setattr(torch, "zeros", must_not_allocate)
    monkeypatch.setattr(torch, "empty", must_not_allocate)
    with pytest.raises(LabError) as raised:
        WeightUpdateMeasurement(optimiser, "mps")
    assert raised.value.code == "weight_update_budget"


@needs_mps
def test_mps_allocation_failure_is_weight_update_memory(monkeypatch):
    parameter = torch.nn.Parameter(torch.zeros(5000, device="mps"))
    optimiser = torch.optim.AdamW([parameter])

    def out_of_memory(*args, **kwargs):
        raise RuntimeError("MPS backend out of memory")

    monkeypatch.setattr(torch, "zeros", out_of_memory)
    with pytest.raises(LabError) as raised:
        WeightUpdateMeasurement(optimiser, "mps")
    assert raised.value.code == "weight_update_memory"


@needs_mps
def test_mps_off_path_waits_nowhere(monkeypatch):
    waits = []
    real_wait = torch.mps.synchronize
    monkeypatch.setattr(torch.mps, "synchronize", lambda: (waits.append("torch"), real_wait()))
    monkeypatch.setattr(timing, "synchronise", lambda device: waits.append(device))
    state, inputs, targets = tiny_mps_state()
    training_step(state.model, state.optimiser, inputs, targets, 1e-3, 1.0)
    assert waits == []
    # With the measurement on, its four waits are the only ones, all inside it.
    measurement = WeightUpdateMeasurement(state.optimiser, "mps")
    training_step(state.model, state.optimiser, inputs, targets, 1e-3, 1.0, weight_measurement=measurement)
    assert waits == ["mps"] * 3
