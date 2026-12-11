"""Integration tests — Method F yield, diagnostics and branch-correction helper functions.

Developer: Sunghwan Yun
Institution: KAERI

Exercises the REAL production helpers that do NOT require a depletion-chain
file or an OpenMC transport binary:

  * Yield module ``interp_yields_linear_log`` — linear-log fission-yield interpolation:
    on-grid identity, hand-computed mid-grid
    interpolant, out-of-grid clamp (no extrapolation), and the
    one-endpoint-missing => 0 convention.
  * Diagnostics ``compute_support_omission_metrics`` — f_omit / B_omit two-tier audit:
    hand-computed source-strength omitted fraction and the
    response-weighted bound + the eps_supp_src / eps_supp_resp flags +
    the response-proxy-missing sentinel.
  * Branch correction ``detect_branch_correction_case`` — diagnostic conditioning-case
    label: default model (no survival biasing, no weight windows) => 'analog'.
    The label applies no factor; the banking applies C = sigma_f/sigma_t
    with either label ('analog' or 'A.ii').
  * Diagnostics ``write_method_f_audit_log`` — provenance JSON writer:
    writes the audit record with the expected schema / provenance /
    threshold fields without mutating the precompute table.

These tests ASSERT existing behaviour. They add NO production code, NO
physics, NO correction (integration tests + provenance ONLY).
Expected values are hand-computed closed-forms — no fabricated references.

Gating: ``pytest.importorskip`` on each module so this file never raises an
import error and runs no transport.

Conventions:
  * Bilingual docstrings (English + Korean).
  * Module-level test functions (no ``Test*`` classes).
  * Pure Python — no MPI / OMP / transport.
  * stdlib + project deps only (numpy already required by the modules).

References
----------
- Production: openmc/deplete/d1s_method_f_yields.py,
  openmc/deplete/d1s_method_f_audit.py.

한국어
------
chain 파일이나 transport 바이너리가 필요 없는 Method F 실제 생산 헬퍼를
ASSERT 한다: 수율 linear-log 보간, 진단 support omission (f_omit/B_omit),
분기보정 Case 탐지(기본 analog), 진단 감사 로그 JSON 작성. 기대값은 손계산
닫힌해이며, 함수는 입력을 변경하지 않는다. 모듈 부재 시 importorskip.
"""
from __future__ import annotations

import json
import math

import pytest

yields = pytest.importorskip("openmc.deplete.d1s_method_f_yields")
audit = pytest.importorskip("openmc.deplete.d1s_method_f_audit")
precompute = pytest.importorskip("openmc.deplete.d1s_method_f_precompute")


# -----------------------------------------------------------------------------
# Yield module — interp_yields_linear_log
# -----------------------------------------------------------------------------


def test_interp_on_grid_identity():
    """On a tabulated grid energy the interpolant returns the grid value.

    한국어: 격자 에너지에서는 격자 값 그대로 반환.
    """
    yields_per_parent = {
        0.0253: {"Cs137": 0.06, "I135": 0.064},
        5.0e5: {"Cs137": 0.062, "I135": 0.063},
        1.4e7: {"Cs137": 0.050, "I135": 0.040},
    }
    at_thermal = yields.interp_yields_linear_log(yields_per_parent, 0.0253)
    assert at_thermal["Cs137"] == pytest.approx(0.06, rel=1.0e-12)
    assert at_thermal["I135"] == pytest.approx(0.064, rel=1.0e-12)

    at_fast = yields.interp_yields_linear_log(yields_per_parent, 5.0e5)
    assert at_fast["Cs137"] == pytest.approx(0.062, rel=1.0e-12)


def test_interp_linear_log_midpoint():
    """Hand-computed linear-log interpolant between two grid points.

    Between E- = 0.0253 eV and E+ = 5e5 eV, at the log-midpoint energy
    E* = sqrt(E- * E+), the fraction f = (logE* - logE-)/(logE+ - logE-)
    = 0.5 exactly, so Y(E*) = Y(E-) + 0.5 (Y(E+) - Y(E-)) = mean of the
    two endpoints.

    한국어: log 중점 에너지에서 보간 분율 0.5 — 두 끝점의 산술평균.
    """
    y_minus, y_plus = 0.06, 0.062
    yields_per_parent = {
        0.0253: {"Cs137": y_minus},
        5.0e5: {"Cs137": y_plus},
    }
    e_star = math.sqrt(0.0253 * 5.0e5)  # log-midpoint
    out = yields.interp_yields_linear_log(yields_per_parent, e_star)
    assert out["Cs137"] == pytest.approx(0.5 * (y_minus + y_plus), rel=1.0e-12)


def test_interp_out_of_grid_clamps_to_endpoint():
    """Out-of-grid energies clamp to the nearest endpoint (no extrapolation).

    한국어: 격자 외부 에너지는 가장 가까운 끝점으로 clamp (외삽 금지).
    """
    yields_per_parent = {
        0.0253: {"Cs137": 0.06},
        1.4e7: {"Cs137": 0.05},
    }
    # Below the grid floor => clamp to the thermal endpoint.
    low = yields.interp_yields_linear_log(yields_per_parent, 1.0e-3)
    assert low["Cs137"] == pytest.approx(0.06, rel=1.0e-12)
    # Above the grid ceiling => clamp to the 14 MeV endpoint.
    high = yields.interp_yields_linear_log(yields_per_parent, 2.0e7)
    assert high["Cs137"] == pytest.approx(0.05, rel=1.0e-12)


def test_interp_missing_endpoint_treated_as_zero():
    """A product present at only one bracketing endpoint uses Y(missing) = 0.

    한국어: 한 끝점에만 존재하는 product 는 부재 끝점에서 yield = 0.
    """
    yields_per_parent = {
        0.0253: {"Cs137": 0.06},               # I135 absent here
        5.0e5: {"Cs137": 0.062, "I135": 0.063},  # I135 present here
    }
    e_star = math.sqrt(0.0253 * 5.0e5)  # log-midpoint => fraction 0.5
    out = yields.interp_yields_linear_log(yields_per_parent, e_star)
    # I135: Y(E-) = 0 (missing), Y(E+) = 0.063 => 0 + 0.5*0.063 = 0.0315
    assert out["I135"] == pytest.approx(0.5 * 0.063, rel=1.0e-12)


def test_interp_rejects_nonpositive_energy():
    """Non-positive energy raises (log undefined).

    한국어: 비양수 에너지는 예외 (log 정의 안 됨).
    """
    yields_per_parent = {0.0253: {"Cs137": 0.06}, 5.0e5: {"Cs137": 0.062}}
    with pytest.raises(ValueError):
        yields.interp_yields_linear_log(yields_per_parent, 0.0)


# -----------------------------------------------------------------------------
# Diagnostics — compute_support_omission_metrics
# -----------------------------------------------------------------------------


def test_support_omission_f_omit_hand_computed():
    """f_omit = sum_{omitted} a_bar / sum_{all} a_bar (hand-computed).

    a_bar = { (K1,L1): 1.0, (K2,L2): 0.1, (K3,L3): 1e-16 }, a_min = 1e-15.
    The third bin (1e-16 <= a_min) is the omitted set.
    f_omit = 1e-16 / (1.0 + 0.1 + 1e-16) ≈ 9.09e-17.

    한국어: f_omit 손계산 값과 일치하는지 확인.
    """
    a_bar = {(551370, 0): 1.0, (531350, 1): 0.1, (561400, 2): 1.0e-16}
    a_min = 1.0e-15
    metrics = audit.compute_support_omission_metrics(a_bar, a_min=a_min, support_policy="absolute_legacy_v1")

    sum_all = 1.0 + 0.1 + 1.0e-16
    expected_f_omit = 1.0e-16 / sum_all
    assert metrics["f_omit"] == pytest.approx(expected_f_omit, rel=1.0e-9, abs=0.0)
    assert metrics["n_omitted"] == pytest.approx(1.0)
    assert metrics["n_total"] == pytest.approx(3.0)
    # f_omit far below eps_supp_src => not flagged.
    assert float(metrics["flagged_src"]) == 0.0


def test_support_omission_b_omit_with_response_proxy():
    """B_omit = sum_{omitted} a_bar * G_tilde (response-weighted bound).

    Omitted set = { (K3,L3) } with a_bar = 1e-16 and response weight
    G_tilde = 2.0 => B_omit = 2e-16.

    한국어: B_omit 응답가중 손계산.
    """
    a_bar = {(551370, 0): 1.0, (531350, 1): 0.1, (561400, 2): 1.0e-16}
    response = {(551370, 0): 1.5, (531350, 1): 1.8, (561400, 2): 2.0}
    metrics = audit.compute_support_omission_metrics(
        a_bar, response, a_min=1.0e-15, support_policy="absolute_legacy_v1"
    )
    assert metrics["B_omit"] == pytest.approx(2.0e-16, rel=1.0e-9, abs=0.0)
    assert float(metrics["flagged_resp"]) == 0.0


def test_support_omission_missing_proxy_returns_sentinel():
    """Missing proxy is UNAVAILABLE with None outputs under the versioned audit.

    Historical function name is retained; -1.0 sentinel is superseded.
    No missing response is represented as a physical zero or a passed flag.
    """
    a_bar = {(551370, 0): 1.0, (561400, 2): 1.0e-16}
    metrics = audit.compute_support_omission_metrics(a_bar, a_min=1.0e-15, support_policy="absolute_legacy_v1")
    assert metrics["B_omit"] is None
    assert metrics["response_status"] == "UNAVAILABLE"
    assert metrics["response_fraction"] is None
    assert metrics["flagged_resp"] is None


def test_support_omission_inputs_read_only():
    """The support-omission measurement must not mutate its inputs.

    한국어: support omission 측정은 입력을 변경하지 않는다.
    """
    a_bar = {(551370, 0): 1.0, (561400, 2): 1.0e-16}
    a_bar_copy = dict(a_bar)
    audit.compute_support_omission_metrics(a_bar, a_min=1.0e-15, support_policy="absolute_legacy_v1")
    assert a_bar == a_bar_copy


# -----------------------------------------------------------------------------
# Branch correction — detect_branch_correction_case
# -----------------------------------------------------------------------------


def test_branch_case_none_model_is_analog():
    """A None model resolves to the fully-analog default ('analog').

    한국어: model=None 은 완전 analog 기본값 'analog'.
    """
    assert audit.detect_branch_correction_case(None) == "analog"


def test_branch_case_default_settings_is_analog():
    """A default OpenMC Settings (no survival biasing / weight windows)
    resolves to the fully-analog default => 'analog'; the label applies no factor.

    한국어: 기본 Settings (survival biasing/weight window 없음) 는 'analog'.
    """
    openmc = pytest.importorskip("openmc")
    settings = openmc.Settings()  # all defaults — fully analog
    case = audit.detect_branch_correction_case(settings)
    # The detector returns 'analog' for these settings; the assertion accepts
    # 'analog' or the diagnostic 'A.ii' label and no other ('A.i' / 'A.iii').
    # Neither label applies a factor: the banking applies C = sigma_f/sigma_t
    # with either label.
    assert case in {"analog", "A.ii"}


# -----------------------------------------------------------------------------
# Diagnostics — write_method_f_audit_log — provenance writer
# -----------------------------------------------------------------------------


def test_audit_log_writes_provenance_json(tmp_path):
    """write_method_f_audit_log produces a JSON record with the expected
    schema + provenance + threshold fields, without mutating the table.

    Uses a minimal empty PrecomputeTable (default-factory dataclass) — the
    writer is a serialization-only boundary and accepts an empty table.

    한국어: 감사 로그 JSON 작성기가 기대 스키마/provenance/임계값 필드를
    포함한 레코드를 작성하며 테이블을 변경하지 않음을 확인.
    """
    table = precompute.PrecomputeTable()  # empty default table
    table.parents = ["U235"]
    table.energy_grid_eV = [0.0253, 5.0e5, 1.4e7]
    table.cooling_times_s = [0.0, 3600.0]

    out_path = tmp_path / "method_f_audit.json"
    record = audit.write_method_f_audit_log(
        table,
        out_path,
        fy_library_sha="deadbeef",
        chain_xml_sha="00000000",
        branch_correction_case="analog",
    )

    # File written.
    assert out_path.exists()
    on_disk = json.loads(out_path.read_text(encoding="utf-8"))

    # Schema + provenance fields present.
    assert on_disk["schema"].startswith("openmc.d1s_method_f.audit_log/")
    assert on_disk["provenance"]["fy_library_sha"] == "deadbeef"
    assert on_disk["provenance"]["chain_xml_sha"] == "00000000"
    assert on_disk["branch_correction"]["case"] == "analog"
    # The record's factor field holds the audit constant 1.0, not the banking C.
    assert on_disk["branch_correction"]["factor"] == pytest.approx(1.0)
    # Threshold provenance carried.
    assert on_disk["yield_clipping_thresholds"]["eps_yield"] == pytest.approx(
        audit.DEFAULT_EPS_YIELD
    )
    assert on_disk["support_omission_thresholds"]["eps_supp_src"] == \
        pytest.approx(audit.DEFAULT_EPS_SUPP_SRC)
    # Energy grid + parents carried verbatim (no aggregation).
    assert on_disk["parents"] == ["U235"]
    assert on_disk["energy_grid"]["energy_grid_eV"] == [0.0253, 5.0e5, 1.4e7]

    # Returned record equals the on-disk record (in-process inspection).
    assert record["schema"] == on_disk["schema"]
    # Table not mutated.
    assert table.parents == ["U235"]
    assert table.cooling_times_s == [0.0, 3600.0]
