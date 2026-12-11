"""Tests of the standard error of a reduction total in power-of-two scaled form.
총합 표준오차의 2의 거듭제곱 척도 계산 시험.

Developer: Sunghwan Yun
Institution: KAERI

Quantity: sigma_T = sqrt(sum_r (T_r - mean)**2 / (n*(n-1))) [dose/s], with T_r the
realization totals (summed before squaring) and mean their rounded mean.  Every test reaches it
through ``reduce_unified_batch_scores`` with one key, a unit factor and a unit source scale, so the
realization totals equal the input vector bit for bit (checked in every call).

References are exact.  Each double is an integer ratio; the deviations are taken from the code's own
rounded mean, because the squaring is what is under test; the square root is evaluated with
``decimal`` at 50 significant digits.  The reference built on the exact mean is computed alongside
and reported, never substituted.  The unscaled expression that the scaled form replaces is kept
below verbatim as the control of every test.

Requirements raise ``RequirementError`` explicitly and never use ``assert``, so the tests keep
their meaning under ``python -O``.  Run under pytest, or as a script: exit status 0 means every test
passed.  With ``E48_TEST_CANARY=1`` the script also runs a test whose expectation is deliberately
wrong; that run must exit non-zero.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np

from openmc.deplete import d1s

KEY = (270590, 102, 270600, 0, 0)           # one full key; its factor is 1
BASIS = 'e' * 64                            # basis identifier of the one-key factors
REL_TOL = Fraction(1, 10**13)               # relative tolerance against the exact reference
SIZE_FACTOR = 100                           # a distortion is tested only if REL_TOL <= distortion / 100
DIGITS = 50                                 # significant digits of the reference square root
COUNTS = (2, 3, 5, 20, 30)                  # realization counts of the seeded corpus
CORPUS_VECTORS = 100_000                    # seeded vectors, magnitudes 1E-140 ... 1E140
EDGE_VECTORS = 20_000                       # seeded vectors at the normal-square and overflow edges
SEED = 20261013                             # corpus seed
HALF_MAX_POW2 = 1 << 1023                   # count * peak**2 at or below this cannot overflow a sum
RESULTS: dict = {}                          # measured values per test, printed by the script runner

_FACTORS = []
_CORPUS = []


class RequirementError(Exception):
    """A requirement of these tests is not met; 시험 요구 불충족."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RequirementError(message)


def _factors() -> d1s.FrozenUnifiedFactors:
    if not _FACTORS:
        _FACTORS.append(d1s.FrozenUnifiedFactors((KEY,), BASIS, (1.0,)))
    return _FACTORS[0]


def _reduce(totals) -> tuple[float, float]:
    """Total SEM through the production reduction (one key, factor 1, scale 1) -> (std_dev, mean) [dose/s]."""
    raw = np.asarray(totals, dtype=np.float64).reshape(-1, 1)
    result = d1s.reduce_unified_batch_scores(d1s.UnifiedBatchScores((KEY,), BASIS, raw), _factors(), 1.0)
    _require(result.status == 'COMPUTED', f'status {result.status!r}')
    _require(np.asarray(result.total_realizations, dtype=np.float64).tobytes() == raw[:, 0].tobytes(),
             'realization totals differ from the input vector')
    _require(result.std_dev_interval == (result.std_dev, result.std_dev), 'interval differs from std_dev')
    return float(result.std_dev), float(result.mean)


def _unscaled(totals) -> float:
    """The former unscaled expression, verbatim (the control); 기존 비척도 식."""
    totals = np.asarray(totals, dtype=np.float64)
    count = totals.shape[0]
    mean = float(totals.mean())
    with np.errstate(over='ignore', under='ignore'):
        std = float(np.sqrt(np.sum((totals-mean)**2) / (count*(count-1))))
    return std


def _bits(x: float) -> str:
    return np.float64(x).tobytes().hex()


def _dyadic(x: float) -> tuple[int, int]:
    """x = p / 2**k exactly, k >= 0 (binary64 denominators are powers of two)."""
    p, q = float(x).as_integer_ratio()
    k = q.bit_length() - 1
    if q != 1 << k:
        raise RequirementError(f'non-dyadic denominator for {x!r}')
    return p, k


def _square_sum_from_rounded_mean(totals, mean: float) -> Fraction:
    """sum_r (T_r - mean)**2 exactly, the deviations exact (not rounded) from the rounded mean."""
    pm, km = _dyadic(mean)
    terms = [_dyadic(t) for t in totals]
    top = max([km] + [k for _, k in terms])
    num = 0
    for p, k in terms:
        d = (p << (top - k)) - (pm << (top - km))      # (T_r - mean) * 2**top, an integer
        num += d * d
    return Fraction(num, 1 << (2 * top))


def _decimal_sqrt(value: Fraction) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = DIGITS
        return (Decimal(value.numerator) / Decimal(value.denominator)).sqrt()


def _relative_error(value: float, reference: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = DIGITS
        return abs(Decimal(value) - reference) / reference


def _tolerance() -> Decimal:
    with localcontext() as ctx:
        ctx.prec = DIGITS
        return Decimal(REL_TOL.numerator) / Decimal(REL_TOL.denominator)


def _reference(totals) -> dict:
    """Exact references: from the code's rounded mean (used) and from the exact mean (reported)."""
    values = [float(t) for t in totals]
    n = len(values)
    mean = float(np.asarray(values, dtype=np.float64).mean())
    rounded = _square_sum_from_rounded_mean(values, mean) / (n * (n - 1))
    exact_mean = sum(Fraction(t) for t in values) / n
    exact = sum((Fraction(t) - exact_mean) ** 2 for t in values) / (n * (n - 1))
    return {'mean': mean, 'ref': _decimal_sqrt(rounded), 'ref_exact_mean': _decimal_sqrt(exact)}


def _named_case(label: str, totals) -> dict:
    """Old (control), new (production reduction) and both references for one input vector."""
    old = _unscaled(totals)
    new, mean = _reduce(totals)
    ref = _reference(totals)
    _require(mean == ref['mean'], f'{label}: reduction mean {mean!r} != rounded mean {ref["mean"]!r}')
    row = {'totals': [repr(float(t)) for t in totals], 'old': repr(old), 'new': repr(new),
           'reference': format(ref['ref'], '.20e'), 'reference_exact_mean': format(ref['ref_exact_mean'], '.20e')}
    if ref['ref'] > 0:
        row['new_relative_error'] = format(_relative_error(new, ref['ref']), '.3e')
        row['old_relative_error'] = (format(_relative_error(old, ref['ref']), '.3e')
                                     if math.isfinite(old) else 'inf')
        with localcontext() as ctx:
            ctx.prec = DIGITS
            row['exact_mean_vs_rounded_mean_reference'] = format(
                abs(ref['ref_exact_mean'] - ref['ref']) / ref['ref'], '.3e')
    RESULTS.setdefault(label, []).append(row)
    return {'old': old, 'new': new, 'ref': ref}


# ------------------------------------------------------------------------------------------------
# Named arms
# ------------------------------------------------------------------------------------------------
def test_subnormal_squares_give_nonzero_standard_error() -> None:
    """Deviations near 1E-171 square below the smallest subnormal: the control gives 0, the
    scaled form the exact value."""
    for totals in ([1.0e-170, 1.25e-170, 0.75e-170, 1.1e-170], [1.0e-170, 1.3e-170]):
        case = _named_case('subnormal_squares', totals)
        _require(case['old'] == 0.0, f'control gives {case["old"]!r}, not 0, on {totals}: the test cannot see the defect')
        _require(case['new'] > 0.0, f'std_dev {case["new"]!r} is not positive on {totals}')
        rel = _relative_error(case['new'], case['ref']['ref'])
        _require(rel <= _tolerance(), f'std_dev {case["new"]!r} differs from the reference by {rel:.3e} on {totals}')


def test_square_underflow_boundary() -> None:
    """Deviations of +-2**-538 square to 0 and of +-2**-537 to the smallest subnormal."""
    _require(float(np.float64(2.0**-538) ** 2) == 0.0, '2**-538 squared is not 0')
    _require(float(np.float64(2.0**-537) ** 2) == 2.0**-1074, '2**-537 squared is not 2**-1074')
    for magnitude, old_is_zero in ((2.0**-538, True), (2.0**-537, False)):
        totals = [magnitude, -magnitude]
        case = _named_case('square_underflow_boundary', totals)
        _require((case['old'] == 0.0) == old_is_zero,
                 f'control gives {case["old"]!r} for deviations +-{magnitude!r}')
        rel = _relative_error(case['new'], case['ref']['ref'])
        _require(rel <= _tolerance(), f'std_dev {case["new"]!r} differs from the reference by {rel:.3e}')


def test_subnormal_squares_distort_the_control_only() -> None:
    """Deviations near 2**-530 square into the subnormal range (about 14 significant bits)."""
    for totals in ([x * 2.0**-530 for x in (1.37, -0.29, 0.83, -1.91)],
                   [1.2345678901234567 * 2.0**-530, -1.2345678901234567 * 2.0**-530]):
        case = _named_case('subnormal_distortion', totals)
        distortion = _relative_error(case['old'], case['ref']['ref'])
        _require(distortion >= SIZE_FACTOR * _tolerance(),
                 f'control distortion {distortion:.3e} is below {SIZE_FACTOR} x tolerance: this test is untested for the claim')
        rel = _relative_error(case['new'], case['ref']['ref'])
        _require(rel <= _tolerance(), f'std_dev {case["new"]!r} differs from the reference by {rel:.3e}')


def test_overflowing_squares_stay_finite() -> None:
    """Deviations near 1E200 overflow when squared: the control gives inf, the scaled form a finite value."""
    for totals in ([1.0e200, -1.0e200, 3.0e200, 0.5e200], [1.0e200, -2.0e200]):
        case = _named_case('overflowing_squares', totals)
        _require(math.isinf(case['old']), f'control gives {case["old"]!r}, not inf, on {totals}')
        _require(math.isfinite(case['new']), f'std_dev {case["new"]!r} is not finite on {totals}')
        rel = _relative_error(case['new'], case['ref']['ref'])
        _require(rel <= _tolerance(), f'std_dev {case["new"]!r} differs from the reference by {rel:.3e}')


def test_equal_totals_give_positive_zero() -> None:
    """Equal totals whose mean is exact: both forms give +0.0."""
    for totals in ([3.5, 3.5, 3.5], [0.0, 0.0], [0.75] * 20, [2.0**-1000] * 5, [2.0**900] * 30):
        old = _unscaled(totals)
        new, _ = _reduce(totals)
        _require(_bits(old) == _bits(0.0) and _bits(new) == _bits(0.0),
                 f'equal totals {totals[:2]}...: control {old!r}, std_dev {new!r}')
        RESULTS.setdefault('equal_totals', []).append({'totals': repr(totals[0]), 'count': len(totals),
                                                       'old': repr(old), 'new': repr(new)})


# ------------------------------------------------------------------------------------------------
# Seeded corpus
# ------------------------------------------------------------------------------------------------
def _pairs(rng: np.random.Generator, count: int, magnitudes) -> np.ndarray:
    """Zero-sum vector of +x/-x pairs at (even, odd) positions; an odd count ends with 0."""
    values = np.zeros(count, dtype=np.float64)
    for k, magnitude in enumerate(magnitudes):
        x = float(magnitude) * (1.0 + float(rng.random()))
        if rng.random() < 0.5:
            x = -x
        values[2 * k], values[2 * k + 1] = x, -x
    return values


def _classify(values: np.ndarray) -> tuple[str, bool]:
    """Exact class of the unscaled computation on these totals, independent of the code under test.

    CLEAN: every nonzero square of the rounded deviations is normal, count*peak**2 <= 2**1023 and
    sum/(n(n-1)) >= 2**-1021.  ZERO: every deviation is 0.  Otherwise OVERFLOW, SUBNORMAL_SQUARE or
    SUBNORMAL_QUOTIENT.  The flag is True when some deviation would square below the smallest normal
    after scaling by 2**-e (the absorbed small terms of the identity argument).
    """
    n = values.shape[0]
    mean = float(values.mean())
    devs = [float(v) - mean for v in values]          # the deviations the unscaled expression squares
    pairs = [_dyadic(d) for d in devs if d != 0.0]
    if not pairs:
        return 'ZERO', False
    if any(n * p * p > (HALF_MAX_POW2 << (2 * k)) for p, k in pairs):
        return 'OVERFLOW', False
    if any(((p * p) << 1022) < (1 << (2 * k)) for p, k in pairs):
        return 'SUBNORMAL_SQUARE', False
    top = max(k for _, k in pairs)
    s_num = sum((p << (top - k)) ** 2 for p, k in pairs)       # sum = s_num / 2**(2*top)
    if (s_num << 1021) < ((n * (n - 1)) << (2 * top)):
        return 'SUBNORMAL_QUOTIENT', False
    exponent = math.frexp(max(abs(d) for d in devs))[1]
    absorbed = any((abs(p) << 511) < (1 << (exponent + k)) if exponent + k >= 0 else False
                   for p, k in pairs)
    return 'CLEAN', absorbed


def _corpus() -> list:
    """Seeded vectors with old, new, class and the exact square sum (computed once per process)."""
    if _CORPUS:
        return _CORPUS
    rng = np.random.Generator(np.random.PCG64(SEED))
    vectors = []
    for i in range(CORPUS_VECTORS):
        count = COUNTS[i % len(COUNTS)]
        if i % 2 == 0:
            scale = 10.0 ** float(rng.uniform(-140.0, 140.0))
            spread = 10.0 ** float(rng.uniform(-16.0, 0.0))
            offset = float(rng.choice((-1.0, 0.0, 1.0))) * 10.0 ** float(rng.uniform(0.0, 2.0))
            values = scale * (offset + spread * rng.standard_normal(count))
            vectors.append(('common_scale_offset_mean', np.asarray(values, dtype=np.float64)))
        else:
            magnitudes = 10.0 ** rng.uniform(-140.0, 140.0, size=count // 2)
            vectors.append(('wide_range_zero_sum', _pairs(rng, count, magnitudes)))
    for i in range(EDGE_VECTORS):
        count = COUNTS[i % len(COUNTS)]
        if i % 2 == 0:
            vectors.append(('edge_normal_square', _pairs(rng, count, np.exp2(rng.uniform(-545.0, -500.0, size=count // 2)))))
        else:
            vectors.append(('edge_overflow', _pairs(rng, count, np.exp2(rng.uniform(480.0, 515.0, size=count // 2)))))
    for stratum, values in vectors:
        cls, absorbed = _classify(values)
        new, mean = _reduce(values)
        _require(mean == float(values.mean()), f'{stratum}: reduction mean differs from the rounded mean')
        square_sum = _square_sum_from_rounded_mean([float(v) for v in values], mean)
        _CORPUS.append((stratum, values, cls, absorbed, _unscaled(values), new, square_sum))
    return _CORPUS


def test_bit_identity_on_clean_vectors() -> None:
    """Wherever the unscaled computation is clean (or every deviation is 0) both forms agree bit for bit."""
    counts: dict = {}
    mismatches = []
    clean = absorbed_clean = 0
    for stratum, values, cls, absorbed, old, new, _ in _corpus():
        same = _bits(old) == _bits(new)
        key = f'{stratum}|{cls}|{"unchanged" if same else "changed"}'
        counts[key] = counts.get(key, 0) + 1
        if cls in ('CLEAN', 'ZERO'):
            clean += cls == 'CLEAN'
            absorbed_clean += absorbed
            if not same:
                mismatches.append({'stratum': stratum, 'class': cls, 'totals': [v.hex() for v in values.tolist()],
                                   'old': old.hex(), 'new': new.hex()})
    RESULTS['bit_identity'] = {'vectors': len(_corpus()), 'by_stratum_class_outcome': dict(sorted(counts.items())),
                               'clean': clean, 'clean_with_a_square_absorbed_after_scaling': absorbed_clean,
                               'clean_or_zero_changed': len(mismatches), 'first_mismatches': mismatches[:5]}
    _require(clean > 0, 'INCONCLUSIVE: no clean vector in the corpus')
    _require(absorbed_clean > 0, 'INCONCLUSIVE: no clean vector exercises the absorbed small terms')
    _require(not mismatches, f'{len(mismatches)} clean or zero vectors changed; first: {mismatches[:2]}')


def test_accuracy_on_every_vector() -> None:
    """On every corpus vector the scaled form is within 1E-13 of the exact reference from the rounded mean."""
    worst = 0.0
    failures = []
    by_class: dict = {}
    low, high = (1 - REL_TOL) ** 2, (1 + REL_TOL) ** 2
    for stratum, values, cls, _, _, new, square_sum in _corpus():
        n = values.shape[0]
        by_class[cls] = by_class.get(cls, 0) + 1
        if square_sum == 0:
            ok = _bits(new) == _bits(0.0)
            rel = 0.0 if ok else math.inf
        elif not math.isfinite(new):
            ok, rel = False, math.inf
        else:
            ratio = Fraction(new) ** 2 * (n * (n - 1)) / square_sum      # (new / reference)**2, exact
            ok = low <= ratio <= high
            rel = abs(math.sqrt(float(ratio)) - 1.0)
        worst = max(worst, rel)
        if not ok:
            failures.append({'stratum': stratum, 'class': cls, 'new': repr(new), 'relative_error': rel})
    RESULTS['accuracy'] = {'vectors': len(_corpus()), 'by_class': dict(sorted(by_class.items())),
                           'worst_relative_error': worst, 'failures': len(failures), 'first_failures': failures[:5]}
    _require(not failures, f'{len(failures)} vectors outside 1E-13 of the exact reference; first: {failures[:3]}')


def canary_wrong_expectation() -> None:
    """Deliberately wrong expectation; run only with E48_TEST_CANARY=1, it must fail (also under -O)."""
    new, _ = _reduce([1.0, 3.0])
    _require(new == 2.0, f'canary: total SEM of [1, 3] is {new!r}; the deliberately wrong expectation 2.0 is not met')


def _main() -> int:
    tests = [(name, fn) for name, fn in list(globals().items()) if name.startswith('test_') and callable(fn)]
    if os.environ.get('E48_TEST_CANARY') == '1':
        tests.append(('canary_wrong_expectation', canary_wrong_expectation))
    with open(d1s.__file__, 'rb') as stream:
        module_sha256 = hashlib.sha256(stream.read()).hexdigest()
    RESULTS['_run'] = {'module': d1s.__file__, 'module_sha256': module_sha256, 'numpy': np.__version__,
                       'python': sys.version.split()[0], 'optimize_flag': sys.flags.optimize}
    failed = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:          # every failure is reported; the exit status carries it
            failed.append(name)
            print(f'FAIL {name}: {type(exc).__name__}: {exc}', flush=True)
        else:
            print(f'PASS {name}', flush=True)
    RESULTS['_run'].update({'tests': [name for name, _ in tests], 'failed': failed})
    print('E48_RESULTS ' + json.dumps(RESULTS, sort_keys=True), flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(_main())
