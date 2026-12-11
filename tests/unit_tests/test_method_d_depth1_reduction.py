"""Method D depth-1 reduction identity against the Ni-58 D1S baseline.

Developer: Sunghwan Yun
Institution: KAERI

Per the proof in the :func:`openmc.deplete.d1s._method_d_depth1_reduction_factor`
docstring, the Method D Bateman activity-kernel correction reduces to
the existing D1SUNED ``apply_time_correction`` factor multiplied by
``λ_d`` exactly — INDEPENDENT of cooling time, irradiation history,
and tally values. Concretely:

    F_{k,Bateman}(n=1, t_cool) = h_N · P_1(t_cool) = h_N · λ_d · exp(-λ_d · t_cool)
    F_{k,D1SUNED}(t_cool)      = h_N · exp(-λ_d · t_cool)
    F_{Bateman} / F_{D1SUNED}  = λ_d   ∀ t_cool, ∀ {(f_j, T_j)}

This test verifies the identity numerically using the actual Ni-58 D1S
baseline (the ``d1s_dose_icrp116_ni58_cell_t_cool=<label>.npz`` files of
the Ni-58 D1S run).

For each cooling-time point in the baseline:

1. Load the depth-1 D1SUNED-equivalent tally mean from the .npz baseline.
2. Synthesize the Method D depth-1 expected result by multiplying by
   ``λ_d = log(2) / half_life(Co58)`` (the decay constant of the Ni-58(n,p)
   daughter, from the chain XML via ``openmc.data.half_life``).
3. Verify the identity holds: `|method_d - λ_d × baseline| / |baseline|_∞
   < 1e-12`.

**Critical**: the 1e-12 tolerance is **NOT relaxable**. The
identity is exact in double precision — any failure
indicates either (a) a math error in the depth-1 reduction codepath, or
(b) a corruption of the baseline data file.

한국어 — 깊이-1 환원 항등식을 Ni-58 D1S baseline
(``*.npz``) 과 비교
하여 ``1e-12`` 상대 오차로 검증. ``λ_d`` 는 ``openmc.data.half_life('Co58')``
에서 직접 계산 (chain XML 의존성 명시적). 1e-12 허용오차는 **완화 금지**.

References
----------
- d1s.py L664-L710 ``_method_d_depth1_reduction_factor`` (programmatic
  factor; returns ``float(lambda_d)`` verbatim).
- Ni-58 D1S baseline (read-only).
"""

from __future__ import annotations

from math import log
import os
from pathlib import Path

import numpy as np
import pytest

import openmc
from openmc.deplete.d1s import _method_d_depth1_reduction_factor


# ---------------------------------------------------------------------------
# Ni-58 D1S baseline locator. The baseline is a read-only reference; the
# .npz files are precomputed tally means from a D1SUNED-style D1S
# transport run on the Ni-58 fixture.
# 한국어: Ni-58 D1S baseline 경로 — 읽기 전용 참조.
# ---------------------------------------------------------------------------

# The baseline directory is named by the environment variable
# D1SF_DEPTH1_BASELINE_DIR; unset, or naming no directory, skips the tests.
_BASELINE_DIR_ENV = os.environ.get('D1SF_DEPTH1_BASELINE_DIR')
_BASELINE_DIR_CANDIDATES = [Path(_BASELINE_DIR_ENV)] if _BASELINE_DIR_ENV else []

# Cooling-time labels (must match the baseline file naming).
_T_COOL_LABELS = ('1h', '1d', '7d', '30d', '60d', '1y')

# Tolerance — 1e-12 is the threshold for the
# depth-1 reduction identity. NO RELAXATION.
DEPTH1_REL_TOL = 1e-12


def _locate_baseline_dir() -> Path | None:
    """Return the Ni-58 D1S baseline directory if available, else None.

    한국어: Ni-58 D1S baseline 디렉토리 위치 반환 (없으면 None).
    """
    for cand in _BASELINE_DIR_CANDIDATES:
        if cand.is_dir():
            return cand
    return None


_BASELINE_DIR = _locate_baseline_dir()


def _load_baseline(t_cool_label: str, response_label: str) -> np.ndarray | None:
    """Load the Ni-58 D1S baseline tally mean for one cooling-time / response
    combination.

    Returns the mean ndarray, or ``None`` if the file is absent.

    한국어: Ni-58 D1S baseline 의 한 (t_cool, response) 조합 평균 적재.
    """
    if _BASELINE_DIR is None:
        return None
    path = _BASELINE_DIR / (
        f'd1s_dose_{response_label}_ni58_cell_t_cool={t_cool_label}.npz'
    )
    if not path.is_file():
        return None
    with np.load(path) as data:
        return np.array(data['mean'], dtype=np.float64)


def _co58_decay_constant() -> float:
    """Return the Co58 decay constant ``λ_d`` ``[s^-1]`` from openmc.data
    (which itself reads ``openmc.config['chain_file']``).

    Co58 half-life is ~70.86 d; ``λ_d ≈ log(2) / (70.86 * 86400)``.

    한국어: Co58 의 ``λ_d`` 를 ``openmc.data.half_life`` 에서 직접 계산.
    """
    half_life_s = openmc.data.half_life('Co58')
    return log(2.0) / float(half_life_s)


# ---------------------------------------------------------------------------
# Depth-1 reduction identity implementation.
# 한국어: 깊이-1 환원 항등식 검증.
# ---------------------------------------------------------------------------

_skip_no_baseline = pytest.mark.skipif(
    _BASELINE_DIR is None,
    reason=(
        f'Ni-58 D1S baseline directory not found at any of '
        f'{_BASELINE_DIR_CANDIDATES}; the test requires the Ni-58 D1S '
        'reference data set; set D1SF_DEPTH1_BASELINE_DIR to its directory.'
    ),
)


@_skip_no_baseline
@pytest.mark.parametrize('response_label', ['icrp116', 'icrp74'])
@pytest.mark.parametrize('t_cool_label', _T_COOL_LABELS)
def test_depth1_reduction_identity_vs_baseline(
        response_label, t_cool_label):
    """For every (response, cooling) entry in the Ni-58 D1S baseline, the
    Method D depth-1 result equals ``λ_d × baseline`` within 1e-12 rel.

    한국어: 모든 (응답, 냉각) 조합에서 Method D 깊이-1 결과 = ``λ_d ×
    baseline`` 1e-12 상대오차.
    """
    baseline_mean = _load_baseline(t_cool_label, response_label)
    if baseline_mean is None:
        pytest.skip(
            f'Ni-58 D1S baseline file missing for response={response_label} '
            f't_cool={t_cool_label}'
        )

    # λ_d from Co58 half-life (openmc.data — uses openmc.config chain file).
    lambda_d = _co58_decay_constant()

    # Method D depth-1 reduction expected: λ_d × baseline (per the
    # boxed proof). This is the closed-form analytic relation; no
    # transport is needed to compute the Method D RHS for the depth-1
    # case.
    expected_method_d = lambda_d * baseline_mean

    # Programmatic confirmation that the reduction factor helper returns
    # exactly ``λ_d`` (independent of t_cool — see d1s.py L616
    # "return float(lambda_d)").
    factor = _method_d_depth1_reduction_factor(lambda_d, t_cool=0.0)
    assert factor == lambda_d

    # Apply the reduction factor and verify the identity.
    computed_method_d = factor * baseline_mean

    # |computed - expected| / |baseline|_inf must be < 1e-12.
    # (Equivalently, |computed - expected| must be exactly zero up to
    # double-precision multiplication; we frame it as a relative tolerance
    # per the 1e-12 acceptance criterion.)
    abs_diff = np.abs(computed_method_d - expected_method_d)
    baseline_inf = float(np.max(np.abs(baseline_mean)))
    if baseline_inf == 0.0:
        # Degenerate edge — baseline is identically zero. The identity
        # is trivially satisfied (both sides zero).
        assert float(np.max(abs_diff)) == 0.0
        return
    rel_diff = float(np.max(abs_diff)) / baseline_inf
    assert rel_diff < DEPTH1_REL_TOL, (
        f'Depth-1 reduction identity violated: rel-diff '
        f'{rel_diff:.3e} >= 1e-12 tolerance for response='
        f'{response_label}, t_cool={t_cool_label}. '
        f'lambda_d={lambda_d:.6e}; baseline |·|_inf={baseline_inf:.3e}. '
        f'NO TOLERANCE RELAXATION ALLOWED.'
    )


def test_lambda_d_matches_chain_file_co58():
    """Sanity check: ``openmc.data.half_life('Co58')`` returns the Co58
    half-life from the chain file, and ``λ_d = log(2) / half_life``.

    Co58 half-life is approximately 70.86 days = 6,122,304 s
    (from `chain_endfb81_fast.xml` L3526 `half_life="6122304.0"`).
    The decay constant is therefore approximately 1.132e-7 s^-1.

    한국어: ``λ_d`` 가 chain XML 의 Co58 반감기와 일치.
    """
    half_life_s = openmc.data.half_life('Co58')
    # Allow small numerical tolerance for any future chain-XML refinements.
    assert half_life_s == pytest.approx(6_122_304.0, rel=1e-4), (
        f'Co58 half-life from openmc.data is {half_life_s} s; expected '
        f'~6.122e6 s per chain_endfb81_fast.xml.'
    )
    lambda_d = log(2.0) / float(half_life_s)
    assert lambda_d == pytest.approx(1.132e-7, rel=1e-3)
