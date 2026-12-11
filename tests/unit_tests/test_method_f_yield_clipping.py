"""Integration tests — Method F yield-clipping audit metrics (delta_Y / delta_a).

Developer: Sunghwan Yun
Institution: KAERI

Covers the yield-clipping / support-omission audit metrics (boxed
delta_Y / delta_a and the FY clipping audit), via the
REAL production function ``compute_yield_clipping_metrics``. The
expected values are hand-computed normalized-L1 deviations — no fabricated
references.

These tests ASSERT existing diagnostics measurement behaviour. They add NO production
code, NO clipping, NO renormalization (integration tests +
provenance ONLY). The audit function is a DIAGNOSTIC MEASUREMENT: it compares
a pre-clip vector against a post-clip vector and reports the normalized-L1
deviation; it must NOT alter either input.

Checks:
  * delta_Y / delta_a closed-form value for a known clipped-vs-full pair;
  * the recommendation flag fires iff delta_a > eps_yield
    (default 0.5%);
  * read-only invariance of both input vectors;
  * degenerate guards (empty / all-zero pre vector);
  * length-mismatch raises a clear error (defensive measurement contract).

Gating: ``pytest.importorskip('openmc.deplete.d1s_method_f_audit')`` — no
import error, no transport.

Conventions:
  * Bilingual docstrings (English + Korean).
  * Module-level test functions (no ``Test*`` classes).
  * Pure Python — no MPI / OMP / transport.
  * stdlib + project deps only (numpy).

References
----------
- Production: openmc/deplete/d1s_method_f_audit.py
  ``compute_yield_clipping_metrics``.

한국어
------
yield clipping 감사 지표 (delta_Y / delta_a) 를 실제 생산
함수 ``compute_yield_clipping_metrics`` 로 ASSERT. 기대값은 정규화 L1
편차의 손계산이며, 함수는 입력을 변경하지 않는 순수 측정이어야 한다.
권고 플래그는 delta_a > eps_yield (기본 0.5%) 일 때만 설정.
"""
from __future__ import annotations

import pytest

audit = pytest.importorskip("openmc.deplete.d1s_method_f_audit")


_ABS_ZERO = 1.0e-12


def test_delta_known_clip_value():
    """delta_Y / delta_a equal the hand-computed normalized-L1 deviation.

    Pre vector  Y_pre  = [0.10, 0.05, 0.02, 0.01]  (L1 = 0.18)
    Post vector Y_post = [0.10, 0.05, 0.00, 0.01]  (the 0.02 bin clipped)
    L1(|post - pre|) = 0.02
    delta = 0.02 / 0.18 = 0.1111...

    한국어: 손계산 정규화 L1 편차와 일치하는지 확인.
    """
    y_pre = [0.10, 0.05, 0.02, 0.01]
    y_post = [0.10, 0.05, 0.00, 0.01]

    metrics = audit.compute_yield_clipping_metrics(y_pre, y_post)

    expected_delta = 0.02 / 0.18
    assert metrics["delta_Y"] == pytest.approx(expected_delta, rel=1.0e-12)
    assert metrics["delta_a"] == pytest.approx(expected_delta, rel=1.0e-12)
    assert metrics["l1_pre"] == pytest.approx(0.18, rel=1.0e-12)
    assert metrics["l1_abs_diff"] == pytest.approx(0.02, rel=1.0e-12)
    # delta_Y and delta_a are the same normalized-L1 form (different physical
    # interpretation only).
    assert metrics["delta_Y"] == metrics["delta_a"]


def test_flag_fires_above_eps_yield():
    """Recommendation flag set iff delta_a > eps_yield (default 0.5%).

    A clip of 0.02 out of an L1 of 0.18 gives delta ≈ 11.1% > 0.5%, so
    ``flagged`` must be 1.0. The flag is a *recommendation*, not an applied
    correction.

    한국어: delta_a > eps_yield (기본 0.5%) 시 권고 플래그 1.0.
    """
    y_pre = [0.10, 0.05, 0.02, 0.01]
    y_post = [0.10, 0.05, 0.00, 0.01]
    metrics = audit.compute_yield_clipping_metrics(y_pre, y_post)
    assert metrics["delta_a"] > audit.DEFAULT_EPS_YIELD
    assert float(metrics["flagged"]) == 1.0


def test_flag_clear_below_eps_yield():
    """Flag clear when delta_a <= eps_yield.

    A tiny clip (0.0001 out of L1 0.18 => delta ≈ 0.056% < 0.5%) leaves the
    flag unset.

    한국어: delta_a <= eps_yield 시 플래그 미설정.
    """
    y_pre = [0.10, 0.05, 0.02, 0.01]
    y_post = [0.10, 0.05, 0.02, 0.0099]  # clip 0.0001 from last bin
    metrics = audit.compute_yield_clipping_metrics(y_pre, y_post)
    assert metrics["delta_a"] < audit.DEFAULT_EPS_YIELD
    assert float(metrics["flagged"]) == 0.0


def test_custom_eps_yield_threshold():
    """A custom eps_yield threshold shifts the recommendation flag.

    한국어: eps_yield 인자로 임계값을 조정하면 플래그 결과가 달라진다.
    """
    y_pre = [1.0, 1.0]
    y_post = [1.0, 0.98]  # delta = 0.02 / 2.0 = 1%
    # With default 0.5% threshold => flagged.
    default_metrics = audit.compute_yield_clipping_metrics(y_pre, y_post)
    assert float(default_metrics["flagged"]) == 1.0
    # With a 2% threshold => not flagged.
    relaxed = audit.compute_yield_clipping_metrics(
        y_pre, y_post, eps_yield=2.0e-2
    )
    assert float(relaxed["flagged"]) == 0.0
    # delta value itself is unchanged by the threshold.
    assert default_metrics["delta_a"] == pytest.approx(0.01, rel=1.0e-12)
    assert relaxed["delta_a"] == pytest.approx(0.01, rel=1.0e-12)


def test_inputs_are_read_only():
    """The measurement must NOT modify either input vector (read-only).

    한국어: 감사 측정은 두 입력 벡터를 변경하지 않아야 한다 (읽기 전용).
    """
    y_pre = [0.10, 0.05, 0.02, 0.01]
    y_post = [0.10, 0.05, 0.00, 0.01]
    y_pre_copy = list(y_pre)
    y_post_copy = list(y_post)
    audit.compute_yield_clipping_metrics(y_pre, y_post)
    assert y_pre == y_pre_copy
    assert y_post == y_post_copy


def test_all_zero_pre_vector_guard():
    """All-zero pre vector with all-zero post => delta = 0 (degenerate guard).

    With ||Y_pre||_1 = 0 and an identical zero post vector, the normalized
    deviation is defined as 0.0 (no clipping occurred) rather than 0/0.

    한국어: pre 벡터가 모두 0 이고 post 도 0 이면 delta = 0 (0/0 회피).
    """
    metrics = audit.compute_yield_clipping_metrics([0.0, 0.0], [0.0, 0.0])
    assert metrics["delta_Y"] == pytest.approx(0.0, abs=_ABS_ZERO)
    assert float(metrics["flagged"]) == 0.0


def test_length_mismatch_raises():
    """Pre / post length mismatch raises (defensive measurement contract).

    한국어: pre/post 길이 불일치 시 명확한 예외 발생.
    """
    with pytest.raises((ValueError, IndexError)):
        audit.compute_yield_clipping_metrics([0.1, 0.2, 0.3], [0.1, 0.2])
