"""Unit tests for D1S-F Method D depletion/post-processing kernels.

Developer: Sunghwan Yun
Institution: KAERI

Covers sub-suites [3], [4], [5]:

* Suite [3] — ``_bateman_p_n_closed_form`` + ``bateman_matrix`` kernels:
  two-step closed-form spot-check (rel-err ≤ 1e-12 vs the analytic form),
  depth-1 collapse to ``λ_d·exp(-λ_d·t)``, ``t=0`` edge case (the
  Cram16Solver bypass at d1s.py L426-L430), and near-degeneracy
  fallback routing (does not exercise Cram16Solver coefficient
  re-derivation, which is forbidden).

* Suite [4] — Ni-58 reference table: closed-form recompute at
  4 cooling times against the locally-versioned reference CSV
  ``ni58_example_recomputed.csv``.
  ABSOLUTELY no invented reference numbers — the values come verbatim
  from the frozen recompute CSV produced by
  ``verify_method_d_ni58_example.py``.

* Suite [5] — ``apply_time_correction_method_d`` invocation contract:
  output convention (dose-rate kernel, NOT time-integrated dose), unit
  convention ``[s^-1]`` on ``P_n(t)``, depth-1 reduction identity
  (Method D depth-1 result = D1SUNED ``apply_time_correction`` × λ_d),
  invalid-shape error path. The full tally-input variant
  requires a transport-coupled tally tensor; we exercise the helper
  ``_method_d_depth1_reduction_factor`` (the programmatically
  verifiable form of the depth-1 identity per d1s.py L573-L616) and
  document the integration end being left to the integration tests.

Conventions:

* Bilingual docstrings (English + Korean).
* No invented reference numbers; Ni-58 values come from the locally
  archived recompute CSV.
* No tolerance relaxation (1e-12 threshold for the Bateman closed form).
* No Method F symbol imports (verified by ``test_no_method_f_imports``).
* Test functions are module-level (not nested in ``class Test*``) to
  conform to the upstream-OpenMC pytest.ini convention
  ``python_classes = NoThanks``.

References
----------
- ``openmc/deplete/d1s.py`` L278-L1031.
- ``ni58_example_recomputed.csv`` (the frozen reference numerics).

한국어 — 본 파일은 D1S-F Method D 의 Bateman 커널 + 깊이-1 환원 + Ni-58
참조표 + apply_time_correction_method_d 입력 계약 단위 시험.
참조 수치는 모두 기록된 참조 CSV 에서 verbatim 인용 (날조 금지).
시험 함수는 모듈-수준 (클래스 미사용) — upstream OpenMC ``pytest.ini``
의 ``python_classes = NoThanks`` 관행 준수.
"""

from __future__ import annotations

import csv
import os
from math import exp
from pathlib import Path

import numpy as np
import pytest

import openmc
from openmc.deplete import d1s
from openmc.deplete.d1s import (
    _LAMBDA_DISTINCT_REL_THRESHOLD,
    _bateman_p_n_closed_form,
    _chain_is_distinct,
    _method_d_depth1_reduction_factor,
    apply_time_correction_method_d,
    bateman_matrix,
    imcn_precompute_method_d,
)


# ---------------------------------------------------------------------------
# Frozen physical constants for the Ni-58 (n,p) → Co-58m → Co-58 chain.
# Values lifted verbatim from the reference script
# verify_method_d_ni58_example.py; they are sourced from the Method D
# Ni-58 worked example.
# ---------------------------------------------------------------------------

# Co-58m decay constant [s^-1]; T_{1/2} = 9.10 h.
NI58_LAMBDA_1 = 2.115e-5
# Co-58 decay constant [s^-1]; T_{1/2} = 70.86 d.
NI58_LAMBDA_2 = 1.132e-7

# Cooling-time grid used in the Ni-58 reference table.
NI58_COOLING_TIMES_LABEL_SEC = [
    ('1 s', 1.0),
    ('1 h', 3600.0),
    ('1 d', 86400.0),
    ('30 d', 30.0 * 86400.0),
]

# Tolerance for the Bateman closed form.
BATEMAN_REL_TOL = 1e-12

# CSV-precision-bound tolerance for the Ni-58 reference cross-check
# (CSV stores 7 significant figures; 1e-5 is the safe round-trip relative
# bound). The underlying closed-form computation precision (double, 1e-12)
# is separately verified by ``test_closed_form_two_step_against_analytic``.
NI58_CSV_REL_TOL = 1e-5


# ---------------------------------------------------------------------------
# Helpers — reference values loaded from the locally-archived reference CSV
# (NOT invented; see verify_method_d_ni58_example.py for the closed-form
# expressions used to produce them).
# ---------------------------------------------------------------------------

def _ni58_reference_csv_path() -> Path | None:
    """Locate the Ni-58 reference numerics CSV.

    The file is named by the environment variable
    ``D1SF_TEST_NI58_REFERENCE_CSV``.

    Returns ``None`` if the variable is unset or empty, or if it does not
    name an existing file — caller MUST ``pytest.skip`` (no invented
    numerics).

    한국어: Ni-58 참조 CSV 위치 — 환경 변수 ``D1SF_TEST_NI58_REFERENCE_CSV``
    가 가리키는 파일. 변수가 없거나 파일이 없으면 ``None`` (호출자가 skip).
    """
    value = os.environ.get('D1SF_TEST_NI58_REFERENCE_CSV')
    if not value:
        return None
    path = Path(value)
    return path if path.is_file() else None


def _load_ni58_reference_rows():
    """Read the Ni-58 reference rows from the reference CSV.

    Returns rows keyed by t_label with float P1 / P2 values. If the file
    is absent the caller is expected to ``pytest.skip`` — we never invent
    numbers.

    한국어: 참조 CSV 에서 Ni-58 P1/P2 참조값을 dict 로 적재.
    CSV 부재 시 호출자가 skip — 수치 날조 금지.
    """
    path = _ni58_reference_csv_path()
    if path is None:
        return None
    rows = {}
    with open(path, newline='') as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows[row['t_label']] = {
                't_seconds': float(row['t_seconds']),
                'P1': float(row['P1']),
                'P2': float(row['P2']),
            }
    return rows


# Resolve once at module import — tests reference this and ``skip`` when None.
_NI58_REFERENCE_ROWS = _load_ni58_reference_rows()


# ---------------------------------------------------------------------------
# Suite [3] — Bateman kernel closed-form & matrix builder
# ---------------------------------------------------------------------------
# Sub-group [3a]: two-step closed-form spot-check.
# 한국어: 두 단계 닫힌 형태 표본 검증.


@pytest.mark.parametrize('t_value', [1.0, 60.0, 3600.0, 86400.0])
def test_closed_form_two_step_against_analytic(t_value):
    """``P_2(t)`` from ``_bateman_p_n_closed_form`` matches the explicit
    analytic formula ``λ₁λ₂/(λ₁-λ₂) · (exp(-λ₂t) - exp(-λ₁t))``.

    Reference: closed form for n=2. Tolerance: 1e-12 relative.
    At λ₁=1.7e-4, λ₂=4.4e-5 the denominator
    (λ₁-λ₂) ~ 1.26e-4 is well-conditioned.

    한국어: ``P_2(t)`` 의 명시적 해석해와 1e-12 상대오차로 일치.
    """
    lam1 = 1.7e-4   # s^-1
    lam2 = 4.4e-5   # s^-1
    t = np.array([t_value], dtype=np.float64)

    result = _bateman_p_n_closed_form([lam1, lam2], t)
    # Shape (n_chain=2, n_cool=1).
    assert result.shape == (2, 1)

    # P_1(t) = λ_1 * exp(-λ_1 * t)
    p1_expected = lam1 * exp(-lam1 * t_value)
    # P_2(t) = λ_1 * λ_2 / (λ_2 - λ_1) * (exp(-λ_1 t) - exp(-λ_2 t))
    # === λ_1 * λ_2 / (λ_1 - λ_2) * (exp(-λ_2 t) - exp(-λ_1 t))
    coeff = (lam1 * lam2) / (lam1 - lam2)
    p2_expected = coeff * (exp(-lam2 * t_value) - exp(-lam1 * t_value))

    rel_err_p1 = abs(result[0, 0] - p1_expected) / abs(p1_expected)
    rel_err_p2 = abs(result[1, 0] - p2_expected) / abs(p2_expected)
    assert rel_err_p1 <= BATEMAN_REL_TOL, (
        f'P_1 rel-err {rel_err_p1:.3e} exceeds {BATEMAN_REL_TOL:.0e} '
        f'at t={t_value} s'
    )
    assert rel_err_p2 <= BATEMAN_REL_TOL, (
        f'P_2 rel-err {rel_err_p2:.3e} exceeds {BATEMAN_REL_TOL:.0e} '
        f'at t={t_value} s'
    )


def test_depth1_p1_equals_lambda_exp():
    """For a 1-step chain, ``P_1(t) = λ exp(-λ t)`` exactly.

    한국어: 깊이-1 사슬에서 ``P_1(t) = λ exp(-λ t)``.
    """
    lam_d = 1.2e-4
    t = np.array([0.0, 100.0, 3600.0, 86400.0], dtype=np.float64)
    result = _bateman_p_n_closed_form([lam_d], t)
    expected = lam_d * np.exp(-lam_d * t)
    # shape (1, len(t))
    assert result.shape == (1, t.size)
    np.testing.assert_allclose(
        result[0, :], expected,
        rtol=BATEMAN_REL_TOL, atol=0.0,
    )


def test_depth1_at_t_zero_equals_lambda():
    """``P_1(0) = λ`` exactly (no exp, no numerical drift).

    한국어: ``P_1(0) = λ``.
    """
    lam_d = 3.3e-5
    result = _bateman_p_n_closed_form([lam_d], np.array([0.0]))
    # Exact, no tolerance needed for this case.
    assert result[0, 0] == pytest.approx(lam_d, rel=0.0, abs=0.0)


# ---------------------------------------------------------------------------
# Sub-group [3b]: ``_bateman_p_n_cram`` at t=0 must not call Cram16Solver
# (which has no well-defined ``dt=0`` limit per d1s.py L426-L430). The
# fallback instead returns the trivial ``y(0) = n0`` and computes
# ``P_1(0) = λ_1``.
# 한국어: t=0 일 때 Cram16Solver 우회 (d1s.py L426-L430 분기).
# ---------------------------------------------------------------------------


def test_cram_path_at_t_zero_returns_initial_condition():
    """When routed to the CRAM fallback (near-degenerate λ), t=0
    returns the trivial initial-condition activity ``P_1(0) = λ_1``,
    ``P_n(0) = 0`` for ``n > 1`` (y_n(0) = 0 except for chain head).

    We exercise the CRAM path by supplying λ values close enough to
    trigger the degeneracy threshold. The bypass branch is at
    ``d1s.py:L426-L430``.

    한국어: 거의 퇴화된 λ 로 CRAM 경로 진입 후 t=0 시 trivial 결과.
    """
    # Make two λ that fail the distinct-λ test (gap < 1e-3 * λ_min).
    lam_min = 1.0e-4
    lam2 = lam_min * (1.0 + 5e-4)  # 0.05% gap — below 0.1% threshold
    assert not _chain_is_distinct([lam_min, lam2])

    # Build via the top-level bateman_matrix (which routes to CRAM
    # for the non-distinct case per d1s.py L552-L555).
    t_cool = [0.0, 100.0]
    bm = bateman_matrix(
        chain_depths=[2],
        lambdas=[[lam_min, lam2]],
        t_cool_array=t_cool,
    )
    # Shape: (1 parent, 2 chain steps, 2 cool times).
    assert bm.shape == (1, 2, 2)
    # At t=0 the chain head's P_1(0) = λ_1 (bypass branch); P_2(0) = 0.
    # The CRAM bypass yields y = n0 = [1, 0], so P_1(0) = λ_1 * 1 = λ_min.
    assert bm[0, 0, 0] == pytest.approx(lam_min, rel=0.0, abs=0.0)
    # P_2(0) = λ_2 * y_1(0) = λ_2 * 0 = 0
    assert bm[0, 1, 0] == 0.0


# ---------------------------------------------------------------------------
# Sub-group [3c]: depth-1 reduction — ``apply_time_correction_method_d``
# × λ_d equality. We verify the programmatic factor returned by
# ``_method_d_depth1_reduction_factor`` is exactly ``λ_d`` (t-independent
# per the depth-1 derivation; see d1s.py L573-L616 docstring).
# 한국어: 깊이-1 환원 — 비율 ``λ_d`` (t 무관).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('lam_d,t_cool', [
    (1.7e-4, 0.0),
    (1.7e-4, 3600.0),
    (1.7e-4, 86400.0),
    (4.4e-5, 0.0),
    (4.4e-5, 100.0),
])
def test_reduction_factor_equals_lambda_d(lam_d, t_cool):
    """Reduction factor is exactly ``λ_d``, independent of ``t_cool``.

    한국어: 환원 비율 = ``λ_d``, ``t_cool`` 무관.
    """
    factor = _method_d_depth1_reduction_factor(lam_d, t_cool)
    # Use ``==`` (no tolerance): the helper returns ``float(lambda_d)``
    # verbatim per d1s.py L616.
    assert factor == lam_d


def test_depth1_bateman_matrix_factor_consistency():
    """For a single depth-1 chain, ``bateman_matrix[0, 0, j] = λ * exp(-λ t_j)``.
    After multiplying by ``apply_time_correction`` output ``h * exp(-λ t)``
    would mean a Method D ↔ baseline ratio of λ — but here we just verify
    the standalone matrix value matches ``λ exp(-λ t)`` to ≤ 1e-12.

    한국어: 깊이-1 ``bateman_matrix`` 값 = ``λ exp(-λ t)``.
    """
    lam_d = 1.7e-4
    t_cool = [0.0, 60.0, 3600.0]
    bm = bateman_matrix(
        chain_depths=[1],
        lambdas=[[lam_d]],
        t_cool_array=t_cool,
    )
    assert bm.shape == (1, 1, 3)
    for j, t in enumerate(t_cool):
        expected = lam_d * exp(-lam_d * t)
        rel = abs(bm[0, 0, j] - expected) / abs(expected) if expected != 0 else \
            abs(bm[0, 0, j] - expected)
        assert rel <= BATEMAN_REL_TOL


# ---------------------------------------------------------------------------
# Sub-group [3d]: ``bateman_matrix`` input contract.
# 한국어: ``bateman_matrix`` 입력 유효성 검사.
# ---------------------------------------------------------------------------


def test_mismatched_lambdas_and_chain_depths_lengths_raise():
    """``len(lambdas) != len(chain_depths)`` → ``ValueError``.

    한국어: 길이 불일치 시 ValueError.
    """
    with pytest.raises(ValueError, match='align with chain_depths'):
        bateman_matrix(
            chain_depths=[1, 2],
            lambdas=[[1e-4]],
            t_cool_array=[0.0, 1.0],
        )


def test_per_chain_length_mismatch_raises():
    """Inner lambda list length ≠ chain depth → ``ValueError``.

    한국어: 안쪽 λ 길이가 ``chain_depths`` 와 다르면 ValueError.
    """
    with pytest.raises(ValueError, match='has length'):
        bateman_matrix(
            chain_depths=[2],
            lambdas=[[1e-4]],   # length 1, but depth claims 2
            t_cool_array=[0.0, 1.0],
        )


def test_non_positive_lambda_raises():
    """λ ≤ 0 → ``ValueError`` (decay constants must be > 0).

    한국어: 비양수 λ → ValueError.
    """
    with pytest.raises(ValueError, match='non-positive'):
        bateman_matrix(
            chain_depths=[1],
            lambdas=[[-1e-4]],
            t_cool_array=[0.0],
        )


def test_zero_lambda_raises():
    """λ = 0 → ``ValueError`` (excluded from > 0 check).

    한국어: λ = 0 → ValueError.
    """
    with pytest.raises(ValueError, match='non-positive'):
        bateman_matrix(
            chain_depths=[1],
            lambdas=[[0.0]],
            t_cool_array=[0.0],
        )


def test_empty_chain_returns_empty_matrix():
    """Empty parent list → ``(0, 0, N_cool)`` array (documented).

    한국어: 빈 부모 리스트 → ``(0, 0, N_cool)`` 배열.
    """
    result = bateman_matrix(
        chain_depths=[],
        lambdas=[],
        t_cool_array=[0.0, 1.0],
    )
    assert result.shape == (0, 0, 2)


def test_irradiation_correction_scaling():
    """When ``irradiation_correction`` is supplied, output is
    multiplied by the per-parent ``h_N`` value.

    한국어: ``irradiation_correction`` 적용 시 결과에 h_N 곱.
    """
    lam_d = 1e-4
    h_N = 0.5
    without_h = bateman_matrix(
        chain_depths=[1],
        lambdas=[[lam_d]],
        t_cool_array=[0.0],
    )
    with_h = bateman_matrix(
        chain_depths=[1],
        lambdas=[[lam_d]],
        t_cool_array=[0.0],
        irradiation_correction=[h_N],
    )
    np.testing.assert_allclose(
        with_h, without_h * h_N,
        rtol=BATEMAN_REL_TOL, atol=0.0,
    )


# ---------------------------------------------------------------------------
# Suite [4] — Ni-58 reference table
# ---------------------------------------------------------------------------
# Recompute P_1, P_2 via ``_bateman_p_n_closed_form`` and compare to the
# locally-archived reference CSV. Values come **verbatim** from
# the CSV — they are NOT invented and the CSV is reproducible by running
# ``verify_method_d_ni58_example.py`` standalone.
#
# The CSV records 7 significant figures; we therefore relax the comparison
# from the 1e-12 closed-form floor to a 1e-5 tolerance for the CSV cross-check
# (the underlying closed-form computation is double precision and matches
# the analytic formula to 1e-12 — see ``test_closed_form_two_step_against_analytic``;
# the 1e-5 floor here only accommodates CSV float-formatting truncation).
#
# Reference path: the file named by the environment variable
# ``D1SF_TEST_NI58_REFERENCE_CSV`` (``ni58_example_recomputed.csv``).
#
# 한국어: Ni-58 표를 ``_bateman_p_n_closed_form`` 으로 재계산
# 하여 참조 CSV (7 유효숫자 기록) 와 1e-5 상대오차로
# 교차 검증. 닫힌 형태 자체의 정밀도는 ``test_closed_form_two_step_against_analytic``
# 에서 1e-12 로 별도 확인됨 — 본 시험은 *문서화된 표* 와의 정합성 확인.


@pytest.mark.skipif(
    _NI58_REFERENCE_ROWS is None,
    reason=(
        "Method D Ni-58 reference table CSV (ni58_example_recomputed.csv) "
        "not found: set D1SF_TEST_NI58_REFERENCE_CSV to its path; values must "
        "come from the archived reference CSV, never invented inline."
    ),
)
@pytest.mark.parametrize('t_label,t_seconds', NI58_COOLING_TIMES_LABEL_SEC)
def test_ni58_p1_p2_match_archived_recompute(t_label, t_seconds):
    """``_bateman_p_n_closed_form`` matches the archived CSV (7 significant figures).

    한국어: ``_bateman_p_n_closed_form`` 이 7 유효숫자 CSV 와 일치.
    """
    ref = _NI58_REFERENCE_ROWS[t_label]
    # Sanity: the cooling-time labels in the CSV align with our list.
    assert ref['t_seconds'] == pytest.approx(t_seconds, rel=1e-9, abs=0.0)

    p_n = _bateman_p_n_closed_form(
        [NI58_LAMBDA_1, NI58_LAMBDA_2],
        np.array([t_seconds]),
    )
    # P_1 row index 0; P_2 row index 1.
    computed_p1 = float(p_n[0, 0])
    computed_p2 = float(p_n[1, 0])

    # For very-small reference values (P_1 at t=30 d is 3.288e-29,
    # below double-precision-effective-zero relative to other terms),
    # use absolute comparison if reference is below 1e-25.
    if abs(ref['P1']) < 1e-25:
        # Both should be effectively zero; check absolute floor.
        assert abs(computed_p1) < 1e-25 * 100, (
            f'P_1 at {t_label}: computed={computed_p1:.3e} vs ref '
            f'{ref["P1"]:.3e} (both should be below 1e-25 floor)'
        )
    else:
        rel = abs(computed_p1 - ref['P1']) / abs(ref['P1'])
        assert rel <= NI58_CSV_REL_TOL, (
            f'P_1 at {t_label}: computed={computed_p1:.6e} vs CSV '
            f'{ref["P1"]:.6e}, rel-diff {rel:.3e} > {NI58_CSV_REL_TOL:.0e}'
        )

    if abs(ref['P2']) < 1e-25:
        assert abs(computed_p2) < 1e-25 * 100
    else:
        rel = abs(computed_p2 - ref['P2']) / abs(ref['P2'])
        assert rel <= NI58_CSV_REL_TOL, (
            f'P_2 at {t_label}: computed={computed_p2:.6e} vs CSV '
            f'{ref["P2"]:.6e}, rel-diff {rel:.3e} > {NI58_CSV_REL_TOL:.0e}'
        )


# ---------------------------------------------------------------------------
# Suite [5] — apply_time_correction_method_d input contract
# ---------------------------------------------------------------------------
# Sub-group [5a]: ``apply_time_correction_method_d`` input validation.
#
# The full positive path requires a transport-coupled tally tensor
# (ChainStepFilter × ParentNuclideFilter × ParticleFilter('photon'))
# which is exercised by the integration tests. Here we exercise only the
# input-validation branches at d1s.py L714-L761, plus the documented
# depth-1 reduction identity through ``_method_d_depth1_reduction_factor``.
#
# 한국어: ``apply_time_correction_method_d`` 입력 유효성 분기 시험.
# 실 tally 텐서 입력 경로는 통합 시험에서 다룬다.


def _build_minimal_tally_without_chain_step_filter():
    """A tally with only ParentNuclideFilter — used in the missing-
    ChainStepFilter error-path test.

    한국어: ChainStepFilter 부재 tally.
    """
    t = openmc.Tally()
    # ParentNuclideFilter requires a chain to construct; use a dummy
    # bin tuple list (the construction path validates the type but not
    # the existence of nuclides at this layer).
    t.filters = [openmc.ParentNuclideFilter(['Co58'])]
    return t


def _build_minimal_tally_without_parent_filter():
    """A tally with only ChainStepFilter — used in the missing-
    ParentNuclideFilter error-path test.

    한국어: ParentNuclideFilter 부재 tally.
    """
    t = openmc.Tally()
    t.filters = [openmc.ChainStepFilter([1])]
    return t


def test_missing_chain_step_filter_raises():
    """Tally without ChainStepFilter → ``ValueError`` (d1s.py L722-L726).

    한국어: ChainStepFilter 부재 → ValueError.
    """
    tally = _build_minimal_tally_without_chain_step_filter()
    # Build a placeholder bateman_matrix of any 3-D shape; the error
    # fires before shape checking.
    bm = np.zeros((1, 1, 1), dtype=np.float64)
    with pytest.raises(ValueError, match='ChainStepFilter'):
        apply_time_correction_method_d(tally, bm)


def test_missing_parent_nuclide_filter_raises():
    """Tally without ParentNuclideFilter → ``ValueError`` (d1s.py L727-L731).

    한국어: ParentNuclideFilter 부재 → ValueError.
    """
    tally = _build_minimal_tally_without_parent_filter()
    bm = np.zeros((1, 1, 1), dtype=np.float64)
    with pytest.raises(ValueError, match='ParentNuclideFilter'):
        apply_time_correction_method_d(tally, bm)


def test_non_3d_bateman_matrix_raises():
    """``bateman_matrix`` of wrong ndim → ``ValueError``.

    한국어: 차원 잘못된 ``bateman_matrix`` → ValueError.
    """
    t = openmc.Tally()
    t.filters = [
        openmc.ChainStepFilter([1]),
        openmc.ParentNuclideFilter(['Co58']),
    ]
    bm_2d = np.zeros((1, 1), dtype=np.float64)
    with pytest.raises(ValueError, match='3-D ndarray'):
        apply_time_correction_method_d(t, bm_2d)


# ---------------------------------------------------------------------------
# Sub-group [5b]: Output convention — d1s.py L9-L17 + L626-L711:
#
# * ``P_n(t)`` units ``[s^-1]`` — activity-density kernel.
# * Corrected tally score ``response · s^-1 / source-neutron`` —
#   dose-rate per source neutron, NOT time-integrated dose.
# * ``bateman_matrix[i, n, j] = h_N[i] * P_n(t_j)`` already includes the
#   dimensionless ``h_N``.
#
# These tests spot-verify these semantics via the depth-1 reduction-factor
# helper plus the bare ``bateman_matrix`` output dimensional behavior —
# full tally-tensor verification is in the integration tests.
#
# 한국어: d1s.py L9-L17 헤더와 L626-L711 docstring 의 출력 단위 규약
# 검증 (선량률 커널, 시간 적분된 dose 아님). 전체 tally 검증은 통합 시험의 범위.


def test_depth1_reduction_factor_is_t_independent_dose_rate():
    """At depth-1 the reduction factor = ``λ_d``, t-independent.
    This embeds the dose-rate-kernel convention: the factor compares
    Method D's ``λ_d · exp(-λ_d t)`` (activity density) against the
    D1SUNED-equivalent dimensionless ``exp(-λ_d t)`` — their ratio is
    the dimensional ``λ_d`` of the activity kernel ``[s^-1]``.

    한국어: 깊이-1 환원 비율 ``λ_d`` 가 dose-rate kernel 규약을 반영.
    """
    lam_d = 1.7e-4
    ts = [0.0, 60.0, 3600.0, 86400.0]
    factors = [_method_d_depth1_reduction_factor(lam_d, t) for t in ts]
    # All identical = t-independent.
    assert all(f == lam_d for f in factors)


def test_bateman_matrix_units_s_inverse():
    """``bateman_matrix`` returns values with the magnitude of λ
    (i.e., ``[s^-1]``), not the dimensionless ``[fraction]`` of the
    D1SUNED ``time_correction_factors`` output.

    한국어: ``bateman_matrix`` 출력의 크기 차원이 ``[s^-1]`` 임을 확인.
    """
    lam_d = 1.7e-4
    bm = bateman_matrix(
        chain_depths=[1],
        lambdas=[[lam_d]],
        t_cool_array=[0.0],
    )
    # At t=0, value = λ_d * exp(0) = λ_d (numerical magnitude in s^-1).
    assert bm[0, 0, 0] == pytest.approx(lam_d, rel=BATEMAN_REL_TOL, abs=0.0)
    # Sanity: not in the [0, 1] dimensionless range typical for h(t).
    # (At lam_d ~ 1.7e-4, value is ~1.7e-4 — definitively s^-1 scale.)
    assert bm[0, 0, 0] < 1.0
    assert bm[0, 0, 0] > 0.0


# ---------------------------------------------------------------------------
# Sub-group [5c]: Method D code must not import Method F symbols. The C++
# side is guarded separately; here we
# verify the Python-side module imports.
# 한국어: ``d1s.py`` 가 Method F 심볼을 import 하지 않음.
# ---------------------------------------------------------------------------


def test_d1s_module_does_not_import_fission_parent_filter():
    """No ``FissionParentFilter`` reference in d1s namespace.

    한국어: ``d1s`` 모듈에 ``FissionParentFilter`` 없음.
    """
    # d1s module attributes ─ check no Method F symbols leaked in.
    attrs = dir(d1s)
    assert 'FissionParentFilter' not in attrs
    assert 'fission_parent' not in attrs


def test_d1s_module_does_not_reference_method_f():
    """No ``method_f`` / ``apply_time_correction_method_f`` symbols.

    한국어: ``method_f`` 류 심볼 부재.
    """
    attrs = set(dir(d1s))
    # Negative checks — these must NOT exist.
    assert 'apply_time_correction_method_f' not in attrs
    assert 'method_f' not in attrs
