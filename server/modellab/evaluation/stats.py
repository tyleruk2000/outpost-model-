"""The lab's shared statistics for "n of m": pass rates, their intervals and paired tests.

Pure functions on counts and outcomes, standard library only, importing nothing else from
`modellab`, so any lesson can use them (a test reads this module's imports). Every figure
the evaluation lesson's page shows is computed here; the design that fixes each formula
and its known value is `docs/superpowers/specs/2026-12-28-evaluation-lesson-design.md`.

Rules fixed here so two builders get the same number:

- z for a 95% interval is `Z95`, the correctly rounded 97.5th percentile of the normal
  distribution; other levels use `statistics.NormalDist().inv_cdf`.
- Every interval is clamped to its valid range: [0, 1] for a rate, [−1, 1] for a
  difference.
- Percentiles use the nearest-rank rule: with B values sorted ascending as v[1..B], the
  q-th percentile is v[⌈q·B⌉]. For B = 2,000 the 2.5th is v[50] and the 97.5th v[1950].
- Every simulation is seeded with `random.Random(seed)` (seed 0 unless asked), and draws
  in the order its docstring states, so the same input always gives the same figure.
- `interval_reason` is the rule for when no interval may be shown; `rate` and `paired`
  apply it, and nothing else decides it.
"""

import math
import random
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

Unit = Literal["cases", "seeds", "same-request"]
Reason = Literal["nothing-scored", "too-few", "same-request"]
Verdict = Literal["a-more", "b-more", "cannot-tell", "edge", "too-few", "same-request"]

UNITS: tuple[str, ...] = ("cases", "seeds", "same-request")
MIN_N = 5  # the shared rule: an interval is shown from 5 units
Z95 = 1.959963984540054  # the 97.5th percentile of the normal, correctly rounded
Z80 = 0.8416212335729143  # the 80th percentile: power 0.8
EXACT_TEST_LEVEL = 0.05  # the paired verdict needs the exact test's p below this
BOOTSTRAP_MIN_CASES = 10  # fewer cases are not resampled
SPLIT_MIN_CASES = 10  # fewer complete cases: the variance split shows counts only
POWER_MIN_PAIRS = 10  # fewer scored pairs: no power curve
DRAWS = 2000  # bootstrap resamples and the optimism simulation's draws
RUNS = 1000  # coin and power simulations


# --- Checks shared by every function -------------------------------------------------


def _count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a whole number of at least 0, not {value!r}")
    return value


def _unit(unit: object) -> str:
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {', '.join(UNITS)}, not {unit!r}")
    return unit  # type: ignore[return-value]


def _share(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1, not {value!r}")
    return float(value)


def _outcome(value: object) -> bool:
    """One scored outcome: True (right) or False (not right). 1 and 0 are accepted."""
    if value is True or value is False:
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"an outcome must be True or False, not {value!r}")


def _cases(outcomes: Sequence[Sequence[object]]) -> list[list[bool]]:
    cases = [[_outcome(x) for x in case] for case in outcomes]
    if any(not case for case in cases):
        raise ValueError("every case needs at least one scored outcome")
    return cases


def z_value(level: float = 0.95) -> float:
    """The two-sided z for a confidence level: `Z95` at 0.95."""
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, not {level!r}")
    if level == 0.95:
        return Z95
    return NormalDist().inv_cdf(0.5 + level / 2)


# --- The rule for when no interval may be shown --------------------------------------


def interval_reason(n: int, unit: Unit) -> Reason | None:
    """Why no interval may be shown for n units of this kind, or None when one may.

    1. Nothing scored (n = 0): "nothing-scored", the count only.
    2. The same request repeated (unit "same-request"): never an interval, because that
       spread is Ollama's own nondeterminism, not draws from the settings' distribution.
    3. Fewer than `MIN_N` units: "too-few", counts only.
    Units must be independent: several seeds of one case are one case, so a caller passes
    one outcome per case (or per seed of one task, with unit "seeds")."""
    _count(n, "n")
    _unit(unit)
    if n == 0:
        return "nothing-scored"
    if unit == "same-request":
        return "same-request"
    if n < MIN_N:
        return "too-few"
    return None


# --- One pass rate --------------------------------------------------------------------


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for k right of n, clamped to [0, 1].

    centre = (p + z²/2n)/(1 + z²/n); half-width = z·√(p(1−p)/n + z²/4n²)/(1 + z²/n).
    At k = 0 the low end is 0 and at k = n the high end is 1 exactly (as in arithmetic;
    rounding would otherwise give 1.0000000000000002 at 40 of 40). ValueError if n < 1 or
    k is not in 0..n. Computed from n = 1; `rate` decides whether it is shown."""
    _count(k, "k")
    _count(n, "n")
    if n < 1 or k > n:
        raise ValueError(f"need 0 ≤ k ≤ n and n ≥ 1, not k = {k}, n = {n}")
    z = z_value(level)
    p = k / n
    z2 = z * z
    denominator = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominator
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return low, high


@dataclass(frozen=True)
class Rate:
    """A pass rate with the interval the shared rule allows."""

    k: int
    n: int
    unit: Unit
    rate: float | None  # None when n == 0
    low: float | None  # None when not shown
    high: float | None
    shown: bool  # whether an interval may be drawn
    reason: Reason | None
    method: str = "wilson"


def rate(k: int, n: int, *, unit: Unit = "cases", level: float = 0.95) -> Rate:
    """k right of n units, with its Wilson interval when `interval_reason` allows one."""
    _count(k, "k")
    _count(n, "n")
    if k > n:
        raise ValueError(f"k ({k}) cannot be more than n ({n})")
    reason = interval_reason(n, unit)
    low = high = None
    if reason is None:
        low, high = wilson(k, n, level)
    return Rate(k=k, n=n, unit=unit, rate=k / n if n else None, low=low, high=high,
                shown=reason is None, reason=reason)


def wilson_coverage(n: int, p: float, level: float = 0.95) -> float:
    """The exact share of n-case samples, at true pass rate p, whose Wilson interval holds p.

    Sums the binomial probability of every k whose interval contains p."""
    _count(n, "n")
    p = _share(p, "p")
    total = 0.0
    for k in range(n + 1):
        low, high = wilson(k, n, level)
        if low <= p <= high:
            total += math.comb(n, k) * p**k * (1 - p) ** (n - k)
    return total


def wilson_least_coverage(n: int, low: float = 0.0, high: float = 1.0, level: float = 0.95) -> float:
    """The least coverage of the Wilson interval over pass rates in [low, high] within (0, 1).

    Coverage jumps where p crosses an interval's end, so the least is an infimum: it is
    approached at an end, from the side where that interval no longer holds p. Between two
    neighbouring ends the set of k whose interval holds p is fixed (the ends rise with k,
    so the set is a run k₁..k₂), and P(k₁ ≤ X ≤ k₂) has one peak in p, so its least on
    that stretch is at one of the stretch's two ends. This evaluates every stretch's set
    at both of its ends: exact, no grid."""
    _count(n, "n")
    low, high = _share(low, "low"), _share(high, "high")
    if n < 1 or low >= high:
        raise ValueError("need n ≥ 1 and low < high")
    intervals = [wilson(k, n, level) for k in range(n + 1)]
    ends = sorted({low, high} | {e for pair in intervals for e in pair if low < e < high})
    least = math.inf
    for a, b in zip(ends, ends[1:]):
        middle = (a + b) / 2
        held = [k for k, (lo, hi) in enumerate(intervals) if lo <= middle <= hi]
        for p in (a, b):
            least = min(least, sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in held))
    return least


def wilson_width(p: float, n: int, level: float = 0.95) -> float:
    """The Wilson interval's width at n cases and pass rate p, at k = ⌊p·n + 0.5⌋."""
    p = _share(p, "p")
    _count(n, "n")
    if n < 1:
        raise ValueError("n must be at least 1")
    low, high = wilson(math.floor(p * n + 0.5), n, level)
    return high - low


# --- Two settings on the same units ---------------------------------------------------


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """McNemar's exact two-sided p: if each disagreement were a fair coin, the chance of a
    split at least as lopsided as this one.

    p = min(1, 2·Σ_{i=0}^{min(b,c)} C(b+c, i)/2^(b+c)), with b = only A right and
    c = only B right; 1.0 when b + c = 0 (the settings agreed on every unit)."""
    b, c = _count(only_a, "only_a"), _count(only_b, "only_b")
    m = b + c
    if m == 0:
        return 1.0
    tail = sum(math.comb(m, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2**m)


def bonett_price(only_a: int, only_b: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Bonett and Price's adjusted Wald interval for a paired difference in pass rate.

    p̃b = (b + 1)/(n + 2), p̃c = (c + 1)/(n + 2), d̃ = p̃b − p̃c;
    d̃ ± z·√((p̃b + p̃c − d̃²)/(n + 2)), clamped to [−1, 1]. The point to show beside it is
    d = (b − c)/n, not d̃."""
    b, c = _count(only_a, "only_a"), _count(only_b, "only_b")
    _count(n, "n")
    if n < 1 or b + c > n:
        raise ValueError(f"need n ≥ 1 and only_a + only_b ≤ n, not {b} + {c} of {n}")
    z = z_value(level)
    pb = (b + 1) / (n + 2)
    pc = (c + 1) / (n + 2)
    d = pb - pc
    half = z * math.sqrt((pb + pc - d * d) / (n + 2))
    return max(-1.0, d - half), min(1.0, d + half)


@dataclass(frozen=True)
class Paired:
    """Two settings scored on the same units, compared unit by unit."""

    n: int
    both_right: int
    only_a: int
    only_b: int
    both_wrong: int
    difference: float | None  # (only_a − only_b)/n; None when n == 0
    low: float | None  # Bonett and Price, clamped to [−1, 1]; None when not shown
    high: float | None
    p_exact: float | None  # McNemar's exact two-sided p; None when not shown
    shown: bool
    verdict: Verdict
    method: str = "bonett-price"


def paired_counts(both_right: int, only_a: int, only_b: int, both_wrong: int, *,
                  unit: Unit = "cases", level: float = 0.95) -> Paired:
    """`paired` from the four counts, for a caller that has counts rather than outcomes.

    verdict: "a-more" or "b-more" only when the interval excludes zero and p_exact < 0.05;
    "edge" when exactly one of the two holds; "cannot-tell" when neither does;
    "same-request" for that unit and "too-few" below `MIN_N` units (or none), with no
    interval and no p."""
    counts = [_count(x, name) for x, name in ((both_right, "both_right"), (only_a, "only_a"),
                                              (only_b, "only_b"), (both_wrong, "both_wrong"))]
    n = sum(counts)
    reason = interval_reason(n, unit)
    difference = (only_a - only_b) / n if n else None
    table = dict(n=n, both_right=both_right, only_a=only_a, only_b=only_b, both_wrong=both_wrong,
                 difference=difference)
    if reason is not None:
        verdict: Verdict = "same-request" if reason == "same-request" else "too-few"
        return Paired(**table, low=None, high=None, p_exact=None, shown=False, verdict=verdict)
    low, high = bonett_price(only_a, only_b, n, level)
    p = mcnemar_exact(only_a, only_b)
    excludes = low > 0 or high < 0
    significant = p < EXACT_TEST_LEVEL
    if excludes and significant:
        verdict = "a-more" if only_a > only_b else "b-more"
    elif excludes or significant:
        verdict = "edge"
    else:
        verdict = "cannot-tell"
    return Paired(**table, low=low, high=high, p_exact=p, shown=True, verdict=verdict)


def paired(a: Sequence[bool], b: Sequence[bool], *, unit: Unit = "cases",
           level: float = 0.95) -> Paired:
    """a[i] and b[i] are the same unit (one case, or one seed of one task) under two settings.

    ValueError if the lengths differ. verdict: a-more or b-more only when the interval
    excludes zero and p_exact < 0.05; edge when exactly one of the two holds."""
    if len(a) != len(b):
        raise ValueError(f"a and b must score the same units: {len(a)} against {len(b)}")
    pairs = [(_outcome(x), _outcome(y)) for x, y in zip(a, b)]
    return paired_counts(
        sum(1 for x, y in pairs if x and y), sum(1 for x, y in pairs if x and not y),
        sum(1 for x, y in pairs if y and not x), sum(1 for x, y in pairs if not x and not y),
        unit=unit, level=level)


def paired_shared(a: Mapping[Hashable, bool], b: Mapping[Hashable, bool], *, unit: Unit = "cases",
                  level: float = 0.95) -> Paired:
    """`paired` over the units both settings scored, matched by key (a seed, a case id).

    For two settings whose runs do not cover the same units, such as a condition whose run
    at one seed failed: a unit only one of them has is left out, so `Paired.n` is the
    number shared (the caller counts the rest as `len(a) - n` and `len(b) - n`)."""
    shared = [key for key in a if key in b]
    return paired([a[key] for key in shared], [b[key] for key in shared], unit=unit, level=level)


def newcombe(k1: int, n1: int, k2: int, n2: int, level: float = 0.95) -> tuple[float, float, float]:
    """Unpaired difference p1 − p2 and its interval from the two Wilson intervals.

    d − √((p₁ − l₁)² + (u₂ − p₂)²) to d + √((u₁ − p₁)² + (p₂ − l₂)²), clamped to [−1, 1].
    For two settings scored on different cases; settings that share cases use `paired`."""
    l1, u1 = wilson(k1, n1, level)
    l2, u2 = wilson(k2, n2, level)
    p1, p2 = k1 / n1, k2 / n2
    d = p1 - p2
    low = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    high = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, max(-1.0, low), min(1.0, high)


def coin_simulation(only_a: int, only_b: int, *, runs: int = RUNS, seed: int = 0) -> float | None:
    """The share of simulated fair-coin runs at least as lopsided as only_a against only_b.

    Each run tosses b + c coins, one `random()` < 0.5 per coin from `random.Random(seed)`,
    and counts when min(heads, tails) ≤ min(b, c) (two-sided, as the exact test). None
    when b + c = 0."""
    b, c = _count(only_a, "only_a"), _count(only_b, "only_b")
    m = b + c
    if m == 0:
        return None
    rng = random.Random(seed)
    least = min(b, c)
    hits = 0
    for _ in range(runs):
        heads = sum(1 for _ in range(m) if rng.random() < 0.5)
        if min(heads, m - heads) <= least:
            hits += 1
    return hits / runs


# --- Resampling -----------------------------------------------------------------------


def nearest_rank(values: Sequence[float], q: float) -> float:
    """The q-th percentile of values sorted ascending, by the nearest-rank rule.

    With B values v[1..B], the percentile is v[⌈q·B⌉] (at least v[1]); q·B is rounded to
    nine places first, so 0.025 × 2000 is rank 50, not 51."""
    if not values:
        raise ValueError("no values")
    if any(x > y for x, y in zip(values, values[1:])):
        raise ValueError("values must be sorted ascending")
    if not 0 < q <= 1:
        raise ValueError(f"q must be in (0, 1], not {q!r}")
    rank = max(1, math.ceil(round(q * len(values), 9)))
    return values[rank - 1]


def bootstrap_rates(outcomes: Sequence[Sequence[bool]], *, draws: int = DRAWS,
                    seed: int = 0) -> list[float] | None:
    """The pass rates of `draws` resamples of the cases, sorted ascending.

    outcomes[c] are case c's outcomes at its seeds. Each resample draws N cases with
    replacement (`random.Random(seed).choices(range(N), k=N)`, one call per resample) and
    scores right outcomes over all outcomes of the drawn cases, each case contributing all
    its seeds. None below `BOOTSTRAP_MIN_CASES` cases. A picture for teaching: it never
    chooses a sentence, and with few cases it is narrower than it should be."""
    cases = _cases(outcomes)
    if len(cases) < BOOTSTRAP_MIN_CASES:
        return None
    rights = [sum(case) for case in cases]
    totals = [len(case) for case in cases]
    rng = random.Random(seed)
    indices = range(len(cases))
    rates = []
    for _ in range(draws):
        drawn = rng.choices(indices, k=len(cases))
        rates.append(sum(rights[i] for i in drawn) / sum(totals[i] for i in drawn))
    rates.sort()
    return rates


def bootstrap_rate(outcomes: Sequence[Sequence[bool]], *, draws: int = DRAWS, seed: int = 0
                   ) -> tuple[float, float] | None:
    """outcomes[c] are case c's outcomes at its seeds. None below 10 cases.

    The 2.5th and 97.5th nearest-rank percentiles of `bootstrap_rates`."""
    rates = bootstrap_rates(outcomes, draws=draws, seed=seed)
    if rates is None:
        return None
    return nearest_rank(rates, 0.025), nearest_rank(rates, 0.975)


def paired_bootstrap(a: Sequence[Sequence[bool]], b: Sequence[Sequence[bool]], *,
                     draws: int = DRAWS, seed: int = 0) -> tuple[float, float, float] | None:
    """The mean over cases of (A's share right − B's share right), and its case bootstrap.

    a[c] and b[c] are case c's outcomes at its seeds under each setting. Resamples cases as
    `bootstrap_rates` does; returns (difference, 2.5th, 97.5th percentile). None below 10
    cases. A picture for several seeds; it never chooses a sentence (`paired` does)."""
    if len(a) != len(b):
        raise ValueError(f"a and b must score the same cases: {len(a)} against {len(b)}")
    cases_a, cases_b = _cases(a), _cases(b)
    if len(cases_a) < BOOTSTRAP_MIN_CASES:
        return None
    diffs = [sum(x) / len(x) - sum(y) / len(y) for x, y in zip(cases_a, cases_b)]
    n = len(diffs)
    rng = random.Random(seed)
    indices = range(n)
    means = sorted(sum(diffs[i] for i in rng.choices(indices, k=n)) / n for _ in range(draws))
    return sum(diffs) / n, nearest_rank(means, 0.025), nearest_rank(means, 0.975)


# --- How many cases -------------------------------------------------------------------


def cases_needed(p1: float, p2: float, *, level: float = 0.95, power: float = 0.8) -> int | None:
    """Cases per setting to tell two pass rates apart with two separate sets.

    n = (z_{α/2}·√(2p̄(1−p̄)) + z_β·√(p₁(1−p₁) + p₂(1−p₂)))² / (p₁ − p₂)², p̄ = (p₁ + p₂)/2,
    rounded up; no continuity correction; assumes independent cases and the normal
    approximation. None when p₁ = p₂: no number of cases tells two equal rates apart."""
    p1, p2 = _share(p1, "p1"), _share(p2, "p2")
    if p1 == p2:
        return None
    za = z_value(level)
    zb = Z80 if power == 0.8 else NormalDist().inv_cdf(_share(power, "power"))
    mean = (p1 + p2) / 2
    top = za * math.sqrt(2 * mean * (1 - mean)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return math.ceil(top**2 / (p1 - p2) ** 2)


def paired_power(both_right: int, only_a: int, only_b: int, both_wrong: int, n: int, *,
                 draws: int = RUNS, seed: int = 0) -> float | None:
    """The share of simulated n-case paired comparisons whose exact test gives p < 0.05.

    The four counts give the shares of each kind of case. Each draw takes n cases, one
    `random()` u per case from `random.Random(seed)`: only A when u < share only A, only B
    when u < share only A + share only B, otherwise a case on which the two agreed. None
    below `POWER_MIN_PAIRS` scored pairs."""
    counts = [_count(x, "count") for x in (both_right, only_a, only_b, both_wrong)]
    _count(n, "n")
    total = sum(counts)
    if total < POWER_MIN_PAIRS:
        return None
    cut_a = only_a / total
    cut_b = (only_a + only_b) / total
    rng = random.Random(seed)
    p_of: dict[tuple[int, int], float] = {}
    hits = 0
    for _ in range(draws):
        b = c = 0
        for _ in range(n):
            u = rng.random()
            if u < cut_a:
                b += 1
            elif u < cut_b:
                c += 1
        if (b, c) not in p_of:
            p_of[b, c] = mcnemar_exact(b, c)
        if p_of[b, c] < EXACT_TEST_LEVEL:
            hits += 1
    return hits / draws


# --- Run-to-run against case-to-case -------------------------------------------------


@dataclass(frozen=True)
class VarianceSplit:
    """How much of a pass rate's spread comes from seeds and how much from cases."""

    seeds: int  # r: the most seeds any case has; only cases with all r count
    cases: int  # N: the complete cases
    always: int  # complete cases right at every seed
    sometimes: int
    never: int
    rate: float | None
    between: float | None  # B: the population variance of the cases' shares
    within: float | None  # W: the mean of m(1 − m)
    run_to_run: float | None  # σ²_run = W·r/(r − 1)
    case_to_case: float | None  # σ²_case = max(0, B − σ²_run/r)
    se_now: float | None  # SE(N, r)
    se_unlimited_seeds: float | None  # √(σ²_case/N)
    se_twice_cases: float | None  # SE(2N, r)
    shown: bool
    reason: Literal["one-seed", "too-few"] | None


def variance_split(outcomes: Sequence[Sequence[bool]]) -> VarianceSplit:
    """Run-to-run and case-to-case variance of one setting's outcomes at r ≥ 2 seeds.

    outcomes[c] are case c's outcomes at its seeds; r is the most any case has, and only
    cases with all r count. With m_c the case's share right and p their mean, the plain
    split B (variance of m_c) + W (mean of m_c(1 − m_c)) = p(1 − p) puts part of the
    run-to-run noise in B and underestimates it in W by (r − 1)/r, so:
    σ²_run = W·r/(r − 1), σ²_case = max(0, B − σ²_run/r), and
    SE(N, r) = √(σ²_case/N + σ²_run/(N·r)); now = SE(N, r), which is √(B/N) unless the
    clamp at 0 applied; unlimited seeds = √(σ²_case/N); twice the cases = SE(2N, r).
    Computed from one complete case; shown from `SPLIT_MIN_CASES`. reason "too-few" when
    nothing was scored, "one-seed" when r < 2 (run-to-run variation was not measured), and
    "too-few" below 10 complete cases."""
    cases = [[_outcome(x) for x in case] for case in outcomes]
    r = max((len(case) for case in cases), default=0)
    if not any(cases):  # nothing scored: too few cases, not "one seed"
        return VarianceSplit(seeds=0, cases=0, always=0, sometimes=0, never=0, rate=None, between=None,
                             within=None, run_to_run=None, case_to_case=None, se_now=None,
                             se_unlimited_seeds=None, se_twice_cases=None, shown=False, reason="too-few")
    complete = [case for case in cases if len(case) == r] if r else []
    always = sum(1 for case in complete if all(case))
    never = sum(1 for case in complete if not any(case))
    counts = dict(seeds=r, cases=len(complete), always=always,
                  sometimes=len(complete) - always - never, never=never)
    if r < 2:
        return VarianceSplit(**counts, rate=None, between=None, within=None, run_to_run=None,
                             case_to_case=None, se_now=None, se_unlimited_seeds=None,
                             se_twice_cases=None, shown=False, reason="one-seed")
    n = len(complete)
    shares = [sum(case) / r for case in complete]
    p = sum(shares) / n
    between = sum((m - p) ** 2 for m in shares) / n
    within = sum(m * (1 - m) for m in shares) / n
    run = within * r / (r - 1)
    case = max(0.0, between - run / r)

    def se(cases_count: int) -> float:
        return math.sqrt(case / cases_count + run / (cases_count * r))

    too_few = n < SPLIT_MIN_CASES
    return VarianceSplit(**counts, rate=p, between=between, within=within, run_to_run=run,
                         case_to_case=case, se_now=se(n), se_unlimited_seeds=math.sqrt(case / n),
                         se_twice_cases=se(2 * n), shown=not too_few,
                         reason="too-few" if too_few else None)


# --- A judge against the code scorer -------------------------------------------------


@dataclass(frozen=True)
class Agreement:
    """Agreement between two scorers on the replies both gave a verdict on."""

    n: int
    observed: float | None  # po; None when n == 0
    expected: float | None  # pe, the agreement two independent scorers with these shares reach
    kappa: float | None  # None when pe = 1 (one scorer said the same for all) or n == 0


def agreement(a: int, b: int, c: int, d: int) -> Agreement:
    """Agreement and Cohen's kappa for the table [[a, b], [c, d]].

    Rows are the code scorer (right, not right), columns the judge (yes, no).
    po = (a + d)/n; pe = ((a + b)(a + c) + (c + d)(b + d))/n²; κ = (po − pe)/(1 − pe).
    Both depend on the share of right replies in the sample."""
    a, b, c, d = (_count(x, "count") for x in (a, b, c, d))
    n = a + b + c + d
    if n == 0:
        return Agreement(n=0, observed=None, expected=None, kappa=None)
    chance = (a + b) * (a + c) + (c + d) * (b + d)
    observed = (a + d) / n
    expected = chance / n**2
    kappa = None if chance == n * n else (observed - expected) / (1 - expected)
    return Agreement(n=n, observed=observed, expected=expected, kappa=kappa)


# --- Choosing the best of several prompts --------------------------------------------


def optimism(k: int, n: int, p: float, *, draws: int = DRAWS, seed: int = 0) -> float:
    """The mean amount by which the best of k equally good prompts beats their true rate.

    Each draw scores k prompts, each on n cases at true pass rate p (one `random()` < p per
    case from `random.Random(seed)`, prompt by prompt), and takes best score − p; the
    figure is the mean over draws. A simulation, labelled as one on the page."""
    _count(k, "k")
    _count(n, "n")
    p = _share(p, "p")
    if k < 1 or n < 1:
        raise ValueError("need k ≥ 1 and n ≥ 1")
    rng = random.Random(seed)
    total = 0.0
    for _ in range(draws):
        best = max(sum(1 for _ in range(n) if rng.random() < p) for _ in range(k))
        total += best / n - p
    return total / draws
