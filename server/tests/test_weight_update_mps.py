"""The weight-update measurement on Apple's graphics processor (MPS): its arithmetic,
the rounding error bound it is checked against, its memory budget and its refusals.

The bound tests run on CPU tensors everywhere (the pieces, padding and segments) and on
MPS where it exists: only the MPS run tests the MPS kernels' rounding. MPS tests skip
with `needs_mps`'s reason elsewhere (GitHub's Linux runner).
"""

import math
from pathlib import Path

import pytest
import torch

from prerequisites import needs_mps

from modellab.errors import LabError
from modellab.training.weight_updates import (
    MPS_GROUP_VALUES,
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
