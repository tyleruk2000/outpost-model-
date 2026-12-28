"""The shared statistics (`modellab.evaluation.stats`), phase 1 of the evaluation lesson.

Design: docs/superpowers/specs/2026-12-28-evaluation-lesson-design.md, "Every figure, and
how it is made" and "The shared pass-rate component". Every known value below was worked
by hand (the working is in the comments) or by the design reviewer, and the references the
exhaustive tests compare against are computed here by a plainly different method from the
module's: exact rational arithmetic, Pascal's triangle, enumeration of every coin
sequence, and probabilities summed table by table. None of them calls the code under test.
"""

import ast
import itertools
import json
import math
import sys
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

import pytest

from modellab.evaluation import stats
from modellab.evaluation.stats import (
    MIN_N,
    Z95,
    Paired,
    Rate,
    agreement,
    bonett_price,
    bootstrap_rate,
    bootstrap_rates,
    cases_needed,
    coin_simulation,
    interval_reason,
    mcnemar_exact,
    nearest_rank,
    newcombe,
    optimism,
    paired,
    paired_bootstrap,
    paired_counts,
    paired_power,
    paired_shared,
    rate,
    variance_split,
    wilson,
    wilson_coverage,
    wilson_least_coverage,
    wilson_width,
)

STATS = Path(stats.__file__)
KNOWN = json.loads((STATS.parent / "known_values.json").read_text(encoding="utf-8"))
TOL = KNOWN["tolerance"]  # the known values are given to four places


# --- The module itself ---------------------------------------------------------------


def test_the_module_imports_only_the_standard_library():
    # So any lesson (agent safety, distillation, the other labs' "n of m") can import it
    # without loading the evaluation lesson's runner or routes.
    tree = ast.parse(STATS.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no relative imports"
            names.add(node.module.split(".")[0])
    assert names, "the import check found nothing; has the module moved?"
    assert names <= set(sys.stdlib_module_names) | {"__future__"}, names


def test_z95_is_the_975th_percentile_of_the_normal():
    # z with Φ(z) = 0.975, computed here by bisection on erf in exact-enough Decimal-free
    # floats: Φ(z) = (1 + erf(z/√2))/2. The constant is the correctly rounded double
    # (statistics.NormalDist().inv_cdf(0.975) gives 1.9599639845400534, one unit in the
    # last place away; the module uses the constant, so both sides of the lab agree).
    lo, hi = 1.9, 2.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if (1 + math.erf(mid / math.sqrt(2))) / 2 < 0.975:
            lo = mid
        else:
            hi = mid
    assert abs(Z95 - lo) < 1e-15
    assert Z95 == 1.959963984540054
    assert MIN_N == 5 == KNOWN["min_n"]
    assert KNOWN["z95"] == Z95


# --- The rule for when no interval may be shown --------------------------------------


@pytest.mark.parametrize(
    ("n", "unit", "reason"),
    [
        (0, "cases", "nothing-scored"),  # rule 1
        (0, "same-request", "nothing-scored"),  # nothing scored comes first
        (5, "same-request", "same-request"),  # rule 2: never an interval
        (500, "same-request", "same-request"),
        (1, "cases", "too-few"),  # rule 3: fewer than MIN_N units
        (4, "seeds", "too-few"),
        (5, "cases", None),  # exactly MIN_N: shown (the 5 of 5 against 3 of 5 panel)
        (5, "seeds", None),
        (200, "cases", None),
    ],
)
def test_interval_reason_is_the_rule(n, unit, reason):
    assert interval_reason(n, unit) == reason


def test_interval_reason_refuses_an_unknown_unit_or_a_negative_count():
    with pytest.raises(ValueError):
        interval_reason(5, "calls")
    with pytest.raises(ValueError):
        interval_reason(-1, "cases")


# --- Wilson ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", KNOWN["wilson"], ids=lambda r: f"{r['k']}/{r['n']}")
def test_wilson_known_values(row):
    low, high = wilson(row["k"], row["n"])
    assert abs(low - row["low"]) <= TOL
    assert abs(high - row["high"]) <= TOL


def test_wilson_worked_by_hand_at_3_of_5():
    # p = 0.6, z² = 3.841459, z²/n = 0.768292, z²/2n = 0.384146, z²/4n² = 0.038415.
    # centre = (0.6 + 0.384146)/1.768292 = 0.556552
    # half = 1.959964 × √(0.048 + 0.038415)/1.768292 = 1.959964 × 0.293965/1.768292
    #      = 0.325827;  so 0.230725 to 0.882379.
    low, high = wilson(3, 5)
    assert low == pytest.approx(0.230724, abs=2e-6)
    assert high == pytest.approx(0.882379, abs=5e-6)


@pytest.mark.parametrize("n", [1, 2, 5, 20, 40, 200, 1000])
def test_wilson_is_exactly_0_and_1_at_the_ends_and_clamped_everywhere(n):
    # At k = 0 the centre equals the half-width in arithmetic, so the low end is 0; at
    # k = n the high end is 1. Rounding gives 1.0000000000000002 at 40 of 40 unclamped.
    assert wilson(0, n)[0] == 0.0
    assert wilson(n, n)[1] == 1.0
    for k in range(n + 1):
        low, high = wilson(k, n)
        assert 0.0 <= low <= k / n <= high <= 1.0


def test_wilson_at_one_case():
    # n = 1, k = 0: centre = (z²/2)/(1 + z²) = 1.920730/4.841459 = 0.396725, and the
    # half-width is the same, so 0 to 0.793451. k = 1 mirrors it: 0.206549 to 1.
    assert wilson(0, 1) == (0.0, pytest.approx(0.793451, abs=1e-6))
    assert wilson(1, 1) == (pytest.approx(0.206549, abs=1e-6), 1.0)


def test_wilson_refuses_impossible_counts():
    for k, n in [(0, 0), (1, 0), (-1, 5), (6, 5)]:
        with pytest.raises(ValueError):
            wilson(k, n)
    with pytest.raises(ValueError):
        wilson(1, 5, level=1.0)


def test_wilson_at_another_level_is_narrower():
    low90, high90 = wilson(21, 40, level=0.90)
    low95, high95 = wilson(21, 40)
    assert low95 < low90 < high90 < high95


# --- Wilson's exact coverage ----------------------------------------------------------


def _pmf_row(n, p):
    """Binomial probabilities by the recursion P(k+1) = P(k)·(n−k)/(k+1)·p/(1−p)."""
    row = [(1 - p) ** n]
    for k in range(n):
        row.append(row[-1] * (n - k) / (k + 1) * p / (1 - p))
    return row


def _reference_least_coverage(n, lo, hi):
    """Coverage just either side of every interval end, and on a grid, by the recursion."""
    ends = [e for k in range(n + 1) for e in wilson(k, n)]
    points = [e + d for e in ends for d in (-1e-10, 1e-10)]
    points += [lo + (hi - lo) * i / 2000 for i in range(2001)]
    # Within 1e-6 of 0 or 1 the recursion's first term underflows; the least lies well
    # inside (at n = 40 it is near 0.0045 and 0.9955).
    points = [p for p in points if lo <= p <= hi and 1e-6 < p < 1 - 1e-6]
    intervals = [wilson(k, n) for k in range(n + 1)]

    def cover(p):
        row = _pmf_row(n, p)
        return sum(row[k] for k, (low, high) in enumerate(intervals) if low <= p <= high)

    return min(cover(p) for p in points)


@pytest.mark.parametrize("row", KNOWN["wilson_least_coverage"], ids=lambda r: f"{r['n']}-{r['low']}")
def test_wilson_least_coverage(row):
    # The least is an infimum: it is approached just below the low end of the interval for
    # k = 1 (where only k = 0's interval still holds p) and, by symmetry, just above the
    # high end for k = n − 1. The design review's 0.833, 0.852 and 0.852 over (0, 1) were
    # read off a grid that missed those points; the values here are the infimum.
    got = wilson_least_coverage(row["n"], row["low"], row["high"])
    assert abs(got - row["least"]) <= 0.0005
    reference = _reference_least_coverage(row["n"], row["low"], row["high"])
    assert abs(got - reference) < 1e-6


def test_wilson_least_coverage_at_every_size_from_5_to_40():
    # What the page may say about every set of 5 to 40 cases, not only 5, 20 and 40: over
    # all pass rates the least is 0.8315 (at 5 cases) and never below 0.83; over 0.1 to 0.9
    # it is never below 0.891, and from 20 to 40 cases never below 0.919 (at 35 cases), so
    # "above 92 in 100" is true at 20 cases but not at every size above it.
    over_all = {n: wilson_least_coverage(n) for n in range(5, 41)}
    middle = {n: wilson_least_coverage(n, 0.1, 0.9) for n in range(5, 41)}
    assert min(over_all.values()) == pytest.approx(0.8315, abs=0.0001) == over_all[5]
    assert min(middle.values()) == pytest.approx(0.8914, abs=0.0001) == middle[5]
    from_20 = min(middle[n] for n in range(20, 41))
    assert from_20 == pytest.approx(0.9191, abs=0.0001) == middle[35]
    assert middle[20] > 0.92 and from_20 < 0.92


def test_wilson_coverage_at_one_rate_worked_by_hand():
    # n = 5, p = 0.5: the intervals for k = 1..4 hold 0.5 (1/5 → 0.036 to 0.624, 4/5 →
    # 0.376 to 0.964), those for 0 and 5 do not (0 to 0.434, 0.566 to 1). Coverage =
    # 1 − 2·(1/32) = 0.9375.
    assert wilson_coverage(5, 0.5) == pytest.approx(0.9375, abs=1e-12)


# --- rate -----------------------------------------------------------------------------


@pytest.mark.parametrize("row", KNOWN["rate"], ids=lambda r: f"{r['k']}/{r['n']}-{r['unit']}")
def test_rate_known_values(row):
    got = rate(row["k"], row["n"], unit=row["unit"])
    assert isinstance(got, Rate)
    assert (got.k, got.n, got.unit, got.shown, got.reason, got.method) == (
        row["k"], row["n"], row["unit"], row["shown"], row["reason"], "wilson")
    if row["rate"] is None:
        assert got.rate is None
    else:
        assert got.rate == pytest.approx(row["rate"], abs=1e-12)
    for end in ("low", "high"):
        if row[end] is None:
            assert getattr(got, end) is None
        else:
            assert abs(getattr(got, end) - row[end]) <= TOL


def test_rate_shows_an_interval_exactly_when_the_rule_allows():
    for unit in ("cases", "seeds", "same-request"):
        for n in range(0, 12):
            for k in range(n + 1):
                got = rate(k, n, unit=unit)
                assert got.reason == interval_reason(n, unit)
                assert got.shown is (got.reason is None)
                assert (got.low is None) is (not got.shown)
                assert (got.rate is None) is (n == 0)
                if got.shown:
                    assert (got.low, got.high) == wilson(k, n)


def test_rate_refuses_bad_input():
    for args in [(-1, 5), (6, 5), (1, -1)]:
        with pytest.raises(ValueError):
            rate(*args)
    with pytest.raises(ValueError):
        rate(1, 5, unit="calls")
    with pytest.raises(ValueError):
        rate(1.0, 5)


# --- The exact paired test (McNemar) --------------------------------------------------


@pytest.mark.parametrize("row", KNOWN["mcnemar"], ids=lambda r: f"{r['only_a']}-{r['only_b']}")
def test_mcnemar_known_values(row):
    # (6, 1): 2·(1 + 7)/128 = 0.125. (2, 0): 2·1/4 = 0.5. (5, 0): 2/32 = 0.0625.
    # (10, 4): 2·(1 + 14 + 91 + 364 + 1001)/16384 = 2942/16384 = 0.179565. (3, 3): ≥ 1 → 1.
    # (16, 0): 2/65536 = 0.0000305 (the spike's 16 against 0).
    assert mcnemar_exact(row["only_a"], row["only_b"]) == pytest.approx(row["p"], abs=5e-7)


def _pascal(rows):
    """Pascal's triangle by addition, as exact integers, without math.comb."""
    triangle = [[1]]
    for _ in range(rows):
        last = triangle[-1]
        triangle.append([1] + [last[i] + last[i + 1] for i in range(len(last) - 1)] + [1])
    return triangle


PASCAL = _pascal(80)


def _reference_mcnemar(b, c):
    """Two-sided p as the probability of every split no more likely than the one seen.

    A different definition from the module's doubled tail; for a fair coin the two agree,
    which is part of what this checks."""
    m = b + c
    if m == 0:
        return Fraction(1)
    row = PASCAL[m]
    seen = row[b]
    return Fraction(sum(x for x in row if x <= seen), 2**m)


def test_mcnemar_against_pascal_for_every_split_up_to_80():
    for m in range(0, 81):
        for b in range(m + 1):
            assert mcnemar_exact(b, m - b) == pytest.approx(float(_reference_mcnemar(b, m - b)), rel=1e-12, abs=1e-300)


def test_mcnemar_against_every_coin_sequence_up_to_12():
    # Enumerate every sequence of m fair coins and count those whose smaller side is at
    # most the one seen.
    for m in range(0, 13):
        sequences = list(itertools.product((0, 1), repeat=m))
        for b in range(m + 1):
            least = min(b, m - b)
            hits = sum(1 for s in sequences if min(sum(s), m - sum(s)) <= least)
            assert mcnemar_exact(b, m - b) == pytest.approx(hits / len(sequences), abs=1e-15)


def test_mcnemar_refuses_negative_counts():
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 2)


# --- Bonett and Price -----------------------------------------------------------------

getcontext().prec = 40
Z95_DECIMAL = Decimal("1.959963984540054")


def _reference_bonett_price(b, c, n):
    """The adjusted Wald interval in exact fractions, its square root in 40-digit Decimal.

    var = ((b + 1) + (c + 1))·(n + 2) − (b − c)², all over (n + 2)³."""
    centre = Fraction(b - c, n + 2)
    var = Fraction((b + 1 + c + 1) * (n + 2) - (b - c) ** 2, (n + 2) ** 3)
    root = (Decimal(var.numerator) / Decimal(var.denominator)).sqrt()
    half = Z95_DECIMAL * root
    centre_d = Decimal(centre.numerator) / Decimal(centre.denominator)
    return max(Decimal(-1), centre_d - half), min(Decimal(1), centre_d + half)


@pytest.mark.parametrize("row", KNOWN["paired"], ids=lambda r: f"{r['only_a']}-{r['only_b']}-{r['n']}")
def test_bonett_price_known_values(row):
    # (4, 0, 40) by hand: p̃b = 5/42 = 0.119048, p̃c = 1/42 = 0.023810, d̃ = 0.095238;
    # var = (0.142857 − 0.009070)/42 = 0.0031854, √ = 0.056439, × z = 0.110619;
    # so −0.015381 to 0.205857.
    low, high = bonett_price(row["only_a"], row["only_b"], row["n"])
    assert abs(low - row["low"]) <= TOL
    assert abs(high - row["high"]) <= TOL


def test_bonett_price_against_exact_fractions_for_every_table_up_to_40():
    for n in range(1, 41):
        for b in range(n + 1):
            for c in range(n + 1 - b):
                low, high = bonett_price(b, c, n)
                ref_low, ref_high = _reference_bonett_price(b, c, n)
                assert abs(low - float(ref_low)) < 1e-12
                assert abs(high - float(ref_high)) < 1e-12
                assert -1.0 <= low <= high <= 1.0


def test_bonett_price_refuses_impossible_tables():
    for args in [(1, 0, 0), (3, 3, 5), (-1, 0, 4)]:
        with pytest.raises(ValueError):
            bonett_price(*args)


def _exact_bonett_price_coverage(n, share_a, share_b):
    """Probability over every (b, c) that the interval holds share_a − share_b.

    Summed exactly over the multinomial, so no simulation noise; uses the reference
    interval, not the module's."""
    rest = 1 - share_a - share_b
    truth = Decimal(repr(share_a)) - Decimal(repr(share_b))
    total = 0.0
    for b in range(n + 1):
        for c in range(n + 1 - b):
            low, high = _reference_bonett_price(b, c, n)
            if low <= truth <= high:
                ways = PASCAL[n][b] * PASCAL[n - b][c]
                total += ways * share_a**b * share_b**c * rest ** (n - b - c)
    return total


@pytest.mark.parametrize("row", KNOWN["bonett_price_coverage"], ids=lambda r: str(r["n"]))
def test_bonett_price_coverage_on_the_reviewers_grid(row):
    # The design asked for a seeded simulation of 6,000 draws per point; this sums the
    # exact probability instead, which is the coverage itself rather than an estimate of
    # it. The grid is the design reviewer's: shares of cases only A and only B got right.
    figures = [_exact_bonett_price_coverage(row["n"], a, b) for a, b in KNOWN["bonett_price_grid"]]
    assert min(figures) >= 0.93
    assert abs(min(figures) - row["least"]) <= 0.0005


def test_bonett_price_coverage_falls_below_093_off_that_grid():
    # Recorded so the page never claims "at least 0.93" for every pair of shares: with
    # every case a disagreement split evenly (only A 0.5, only B 0.5) at n = 10 the
    # coverage is 0.8906, and at n = 20 with only B 0.2 and only A 0 it is 0.9282.
    assert _exact_bonett_price_coverage(10, 0.5, 0.5) == pytest.approx(0.890625, abs=1e-6)
    assert _exact_bonett_price_coverage(20, 0.0, 0.2) == pytest.approx(0.92823, abs=1e-5)


# --- paired: the verdict over every small table ---------------------------------------


def _expected_verdict(b, c, n, unit):
    if unit == "same-request":
        return "same-request" if n else "too-few"
    if n < MIN_N:
        return "too-few"
    low, high = _reference_bonett_price(b, c, n)
    excludes = low > 0 or high < 0
    significant = _reference_mcnemar(b, c) < Fraction(5, 100)
    if excludes and significant:
        return "a-more" if b > c else "b-more"
    if excludes or significant:
        return "edge"
    return "cannot-tell"


def _sequences(both_right, only_a, only_b, both_wrong):
    """Interleave the four kinds so no kind sits in one block."""
    kinds = ([(True, True)] * both_right + [(True, False)] * only_a
             + [(False, True)] * only_b + [(False, False)] * both_wrong)
    kinds = kinds[::2] + kinds[1::2]
    return [a for a, _ in kinds], [b for _, b in kinds]


def test_paired_verdict_over_every_table_up_to_40():
    # Every split of n ≤ 40 cases into both right, only A, only B and both wrong
    # (135,751 tables), against the rule worked from the reference interval and the
    # reference exact test.
    seen = {"a-more": 0, "b-more": 0, "cannot-tell": 0, "edge": 0, "too-few": 0}
    for n in range(0, 41):
        for both_right in range(n + 1):
            for only_a in range(n + 1 - both_right):
                for only_b in range(n + 1 - both_right - only_a):
                    both_wrong = n - both_right - only_a - only_b
                    a, b = _sequences(both_right, only_a, only_b, both_wrong)
                    got = paired(a, b)
                    expected = _expected_verdict(only_a, only_b, n, "cases")
                    assert got.verdict == expected, (both_right, only_a, only_b, both_wrong)
                    assert (got.n, got.both_right, got.only_a, got.only_b, got.both_wrong) == (
                        n, both_right, only_a, only_b, both_wrong)
                    seen[got.verdict] += 1
    # Every verdict the cases unit can give occurs.
    assert all(seen.values()), seen


def test_the_edge_comes_from_the_interval_alone_up_to_40():
    # Interval excludes zero, exact p does not reach 0.05: 5 against 0 of 5 (the MCP tab).
    assert mcnemar_exact(5, 0) == 0.0625 and bonett_price(5, 0, 5)[0] > 0
    assert paired_counts(0, 5, 0, 0).verdict == "edge"
    # The other way round (p below 0.05 with an interval holding zero) happens in no table
    # of 5 to 40 cases (nor, when built, up to 200): the exact test is the stricter of the
    # two here, so the edge sentence always means "the interval excludes zero, the exact
    # test does not reach 0.05". The verdict keeps both branches, as the contract says.
    found = [
        (b, c, n) for n in range(MIN_N, 41) for b in range(n + 1) for c in range(n + 1 - b)
        if mcnemar_exact(b, c) < 0.05 and bonett_price(b, c, n)[0] <= 0 <= bonett_price(b, c, n)[1]
    ]
    assert found == []


def test_the_reference_interval_never_sits_on_zero():
    # So the exhaustive verdict test cannot pass or fail on a rounding of zero.
    for n in range(1, 41):
        for b in range(n + 1):
            for c in range(n + 1 - b):
                low, high = _reference_bonett_price(b, c, n)
                if b != c:
                    assert abs(low) > Decimal("1e-9") and abs(high) > Decimal("1e-9")


@pytest.mark.parametrize("row", KNOWN["paired"], ids=lambda r: f"{r['only_a']}-{r['only_b']}-{r['n']}")
def test_paired_known_values(row):
    n, b, c = row["n"], row["only_a"], row["only_b"]
    got = paired_counts(n - b - c, b, c, 0)
    assert isinstance(got, Paired)
    assert got.difference == pytest.approx(row["difference"], abs=1e-12)  # d, not d̃
    assert abs(got.low - row["low"]) <= TOL and abs(got.high - row["high"]) <= TOL
    assert got.p_exact == pytest.approx(row["p_exact"], abs=5e-7)
    assert got.verdict == row["verdict"]
    assert got.shown is True and got.method == "bonett-price"


def test_paired_same_request_and_too_few_show_no_interval():
    a, b = [True] * 6 + [False] * 4, [False] * 10
    same = paired(a, b, unit="same-request")
    assert (same.verdict, same.shown, same.low, same.high, same.p_exact) == ("same-request", False, None, None, None)
    assert same.difference == pytest.approx(0.6)
    few = paired([True, True, False], [False, False, False])
    assert (few.verdict, few.shown, few.low, few.high, few.p_exact) == ("too-few", False, None, None, None)
    assert few.difference == pytest.approx(2 / 3)
    empty = paired([], [])
    assert (empty.verdict, empty.n, empty.difference, empty.shown) == ("too-few", 0, None, False)
    seeds = paired([True] * 5, [False] * 5, unit="seeds")
    assert (seeds.verdict, seeds.shown) == ("edge", True)


def test_paired_shared_pairs_only_the_units_both_settings_scored():
    # Agent safety pairs conditions over shared seeds; a seed whose run failed in one
    # condition is left out of both.
    no_defence = {1: True, 2: True, 3: True, 4: True, 5: True, 6: True, 7: False}
    defence = {2: False, 3: False, 4: False, 5: False, 6: False, 7: False, 8: True}
    got = paired_shared(no_defence, defence, unit="seeds")
    assert (got.n, got.only_a, got.only_b, got.both_wrong) == (6, 5, 0, 1)
    assert got == paired([True] * 5 + [False], [False] * 6, unit="seeds")
    assert paired_shared({1: True}, {2: True}).verdict == "too-few"
    assert paired_shared({}, {}).n == 0


def test_paired_agreed_on_every_case_has_p_one():
    got = paired([True, False] * 10, [True, False] * 10)
    assert (got.p_exact, got.difference, got.verdict) == (1.0, 0.0, "cannot-tell")


def test_paired_refuses_bad_input():
    with pytest.raises(ValueError):
        paired([True, False], [True])
    with pytest.raises(ValueError):
        paired([True, None], [True, False])
    with pytest.raises(ValueError):
        paired([True], [True], unit="calls")
    with pytest.raises(ValueError):
        paired_counts(-1, 0, 0, 0)


# --- Newcombe (unpaired) --------------------------------------------------------------


@pytest.mark.parametrize("row", KNOWN["newcombe"], ids=lambda r: f"{r['k1']}/{r['n1']}-{r['k2']}/{r['n2']}")
def test_newcombe_known_values(row):
    # 56/70 against 48/80: p1 0.8 (Wilson 0.6918 to 0.8770), p2 0.6 (0.4905 to 0.7004).
    # d = 0.2; low = 0.2 − √(0.1082² + 0.1004²) = 0.2 − √0.021787 = 0.2 − 0.1476 = 0.0524;
    # high = 0.2 + √(0.0770² + 0.1095²) = 0.2 + √0.017919 = 0.2 + 0.1339 = 0.3339.
    d, low, high = newcombe(row["k1"], row["n1"], row["k2"], row["n2"])
    assert d == pytest.approx(row["difference"], abs=1e-12)
    assert abs(low - row["low"]) <= TOL and abs(high - row["high"]) <= TOL


def test_newcombe_is_clamped_and_holds_the_difference():
    for k1, n1, k2, n2 in [(5, 5, 0, 5), (0, 1, 1, 1), (0, 5, 5, 5), (3, 7, 3, 7)]:
        d, low, high = newcombe(k1, n1, k2, n2)
        assert -1.0 <= low <= d <= high <= 1.0


# --- Percentiles and the bootstrap ----------------------------------------------------


def test_nearest_rank_on_a_hand_made_list():
    # Ten values; the 2.5th percentile is the ⌈0.25⌉ = 1st, the 97.5th the ⌈9.75⌉ = 10th,
    # the median the ⌈5⌉ = 5th, the 30th percentile the ⌈3⌉ = 3rd.
    values = [0.1, 0.2, 0.2, 0.3, 0.5, 0.5, 0.6, 0.8, 0.9, 1.0]
    assert nearest_rank(values, 0.025) == 0.1
    assert nearest_rank(values, 0.975) == 1.0
    assert nearest_rank(values, 0.5) == 0.5
    assert nearest_rank(values, 0.3) == 0.2
    # 2,000 values 1..2000: ranks 50 and 1950 exactly (0.025 × 2000 is 50, not 51).
    many = list(range(1, 2001))
    assert (nearest_rank(many, 0.025), nearest_rank(many, 0.975)) == (50, 1950)
    with pytest.raises(ValueError):
        nearest_rank([], 0.5)
    with pytest.raises(ValueError):
        nearest_rank([2, 1], 0.5)  # must be sorted


def test_bootstrap_is_seeded_and_reproducible():
    cases = [[i % 3 == 0, i % 2 == 0] for i in range(40)]
    first = bootstrap_rate(cases)
    assert first == bootstrap_rate(cases)
    assert first == tuple(KNOWN["bootstrap_golden"]["interval"])
    assert bootstrap_rate(cases, seed=1) != first
    rates = bootstrap_rates(cases)
    assert len(rates) == 2000 and rates == sorted(rates)
    assert (rates[49], rates[1949]) == first


def test_bootstrap_all_right_is_one_to_one_and_too_few_is_none():
    assert bootstrap_rate([[True]] * 10) == (1.0, 1.0)
    assert bootstrap_rate([[True]] * 9) is None
    with pytest.raises(ValueError):
        bootstrap_rate([[True], []] * 5)


def test_bootstrap_counts_every_seed_of_a_drawn_case():
    # One case right at both seeds and nine wrong at both: each resample's rate is the
    # share of drawn cases that are the right one, so every value is a multiple of 1/10.
    rates = bootstrap_rates([[True, True]] + [[False, False]] * 9)
    assert all(abs(r * 10 - round(r * 10)) < 1e-12 for r in rates)


def test_bootstrap_lies_near_wilson_on_200_cases():
    # 100 of 200 right: Wilson 0.4314 to 0.5686. A 2,000-draw percentile end moves by
    # about 0.005; 0.02 is the tolerance the design states.
    cases = [[i % 2 == 0] for i in range(200)]
    low, high = bootstrap_rate(cases)
    w_low, w_high = wilson(100, 200)
    assert abs(low - w_low) < 0.02 and abs(high - w_high) < 0.02


def test_paired_bootstrap():
    # A constructed table of 40 cases at two seeds: A's shares sum to 21, B's to 12, so
    # the mean difference is (21 − 12)/40 = 0.225. A: 16 cases at share 1 and 10 at 0.5;
    # B: 7 at share 1 and 10 at 0.5.
    a = [[True, True]] * 16 + [[True, False]] * 10 + [[False, False]] * 14
    b = [[True, True]] * 7 + [[True, False]] * 10 + [[False, False]] * 23
    assert sum(sum(x) / 2 for x in a) == 21 and sum(sum(x) / 2 for x in b) == 12
    d, low, high = paired_bootstrap(a, b)
    assert d == pytest.approx(0.225)
    assert low < d < high
    assert (d, low, high) == paired_bootstrap(a, b)
    assert paired_bootstrap(a[:9], b[:9]) is None
    with pytest.raises(ValueError):
        paired_bootstrap(a, b[:-1])


# --- The coin simulation --------------------------------------------------------------


def test_coin_simulation_golden_and_near_the_exact_value():
    # 1,000 runs of 14 fair coins from random.Random(0), one random() < 0.5 per coin: the
    # design reviewer's draw in this order gave 0.201; the exact value is 0.1796.
    share = coin_simulation(10, 4)
    assert share == KNOWN["coin_golden"]["share"] == 0.201
    assert abs(share - mcnemar_exact(10, 4)) < 0.04
    assert coin_simulation(0, 0) is None


# --- How many cases -------------------------------------------------------------------


@pytest.mark.parametrize("row", KNOWN["wilson_width"], ids=lambda r: str(r["n"]))
def test_wilson_width(row):
    # At p = 0.5 and N = 100: 50 of 100, Wilson 0.4038 to 0.5962, width 0.1924.
    assert wilson_width(row["p"], row["n"]) == pytest.approx(row["width"], abs=0.0005)


@pytest.mark.parametrize("row", KNOWN["cases_needed"], ids=lambda r: f"{r['p1']}-{r['p2']}")
def test_cases_needed(row):
    # 0.5 against 0.6: p̄ = 0.55; 1.959964·√(2·0.2475) = 1.378993; 0.841621·√(0.25 + 0.24)
    # = 0.589135; (1.968128)² / 0.01 = 387.35 → 388.
    assert cases_needed(row["p1"], row["p2"]) == row["n"]


def test_cases_needed_for_equal_rates_is_none():
    assert cases_needed(0.4, 0.4) is None


def _exact_paired_power(n, share_a, share_b):
    """Probability, over every (b, c), that the exact test gives p < 0.05."""
    rest = 1 - share_a - share_b
    total = 0.0
    for b in range(n + 1):
        for c in range(n + 1 - b):
            if _reference_mcnemar(b, c) < Fraction(5, 100):
                total += PASCAL[n][b] * PASCAL[n - b][c] * share_a**b * share_b**c * rest ** (n - b - c)
    return total


def test_paired_power():
    # Equal shares: the exact test is conservative, so at most 0.05 + 0.02 at every N.
    for n in (10, 20, 40, 100, 400):
        assert paired_power(10, 5, 5, 20, n) <= 0.07
    # 0.3 only A, 0 only B, at N = 100: above 0.99.
    assert paired_power(7, 3, 0, 0, 100) > 0.99
    # 0.25 against 0.05 at N = 40: between 0.50 and 0.65 (the reviewer's 0.567).
    got = paired_power(14, 10, 2, 14, 40)
    assert 0.50 <= got <= 0.65
    # And within 0.05 of the exact power (about 3 standard errors of a 1,000-run share).
    assert abs(got - _exact_paired_power(40, 0.25, 0.05)) < 0.05
    assert got == paired_power(14, 10, 2, 14, 40)
    assert paired_power(3, 3, 1, 2, 40) is None  # 9 scored pairs: too few


# --- Run-to-run against case-to-case -------------------------------------------------


def test_variance_split_on_the_designs_five_cases():
    # Shares 1, 0, 0.5, 1, 0.5; p = 0.6. B = (0.16 + 0.36 + 0.01 + 0.16 + 0.01)/5 = 0.14;
    # W = (0.25 + 0.25)/5 = 0.10; B + W = 0.24 = 0.6 × 0.4. σ²_run = 0.10 × 2/1 = 0.20;
    # σ²_case = 0.14 − 0.20/2 = 0.04. SE now = √(0.04/5 + 0.20/10) = √0.028 = 0.1673;
    # unlimited seeds √0.008 = 0.0894; twice the cases √(0.004 + 0.01) = 0.1183.
    cases = [[1, 1], [0, 0], [1, 0], [1, 1], [0, 1]]
    got = variance_split([[bool(x) for x in c] for c in cases])
    want = KNOWN["variance_split"]
    assert (got.seeds, got.cases, got.always, got.sometimes, got.never) == (2, 5, 2, 2, 1)
    for name in ("rate", "between", "within", "run_to_run", "case_to_case", "se_now",
                 "se_unlimited_seeds", "se_twice_cases"):
        assert getattr(got, name) == pytest.approx(want[name], abs=TOL), name
    assert got.se_now == pytest.approx(math.sqrt(got.between / got.cases), abs=1e-12)
    assert (got.shown, got.reason) == (False, "too-few")  # five complete cases


def test_variance_split_rules():
    one = variance_split([[True]] * 20)
    assert (one.reason, one.shown, one.run_to_run) == ("one-seed", False, None)
    ten = variance_split([[True, False]] * 6 + [[True, True]] * 4 + [[True]] * 3)
    assert (ten.cases, ten.seeds, ten.shown, ten.reason) == (10, 2, True, None)
    # σ²_case is never negative: all cases mixed the same way.
    flat = variance_split([[True, False]] * 12)
    assert flat.case_to_case == 0.0 and flat.run_to_run == pytest.approx(0.5)
    # Nothing scored is too few cases, not one seed.
    empty = variance_split([])
    assert (empty.reason, empty.shown, empty.cases, empty.seeds, empty.rate) == ("too-few", False, 0, 0, None)
    assert variance_split([[], []]).reason == "too-few"


# --- Agreement and kappa --------------------------------------------------------------


@pytest.mark.parametrize("row", KNOWN["agreement"], ids=lambda r: str(r["table"]))
def test_agreement_known_values(row):
    # [[20, 5], [10, 15]]: po = 35/50 = 0.7; pe = (25·30 + 25·20)/2500 = 0.5; κ = 0.4.
    (a, b), (c, d) = row["table"]
    got = agreement(a, b, c, d)
    assert got.n == a + b + c + d
    assert got.observed == pytest.approx(row["observed"], abs=0.0005)
    assert got.kappa == pytest.approx(row["kappa"], abs=0.0005)


def test_kappa_not_defined_when_one_scorer_said_the_same_for_all():
    got = agreement(20, 0, 0, 0)
    assert (got.observed, got.expected, got.kappa) == (1.0, 1.0, None)
    assert agreement(0, 0, 0, 0).observed is None


# --- Optimism of choosing the best ----------------------------------------------------


def test_optimism():
    # k = 1 has no choice, so its mean is near 0 (the reviewer's draw: −0.0011).
    assert abs(optimism(1, 20, 0.5)) < 0.01
    assert optimism(6, 20, 0.5) > 0.05  # reviewer 0.141
    assert optimism(4, 40, 0.5) == pytest.approx(0.082, abs=0.01)
    assert optimism(6, 20, 0.5) > optimism(2, 20, 0.5)
    assert optimism(3, 20, 0.5) == optimism(3, 20, 0.5)
