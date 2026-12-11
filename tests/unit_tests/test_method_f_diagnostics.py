"""D1S-F Method F diagnostics / support-omission / yield-clipping
audit verification.

Developer: Sunghwan Yun
Institution: KAERI

This suite verifies the diagnostics audit module
(:mod:`openmc.deplete.d1s_method_f_audit`): the yield-clipping audit
metrics (delta_Y, delta_a) and the support-omission metrics (f_omit,
B_omit), plus the JSON audit-log writer and the top-level wrapper.

The KEY audit discipline under test: **diagnostics MEASURE, they do NOT
correct**. Each test asserts that the metric functions / audit writer
report omission and clipping AUDITABLY (never silently) and NEVER mutate
the precompute table (no renormalization, no correction factor, no
support-set change).

Test groups:
(1) f_omit_source diagnostic propagation (precompute -> audit log).
(2) b_omit_response diagnostic (placeholder surfaced + computed metric).
(3) yield-clipping placeholder audit (None preserved, not fabricated).
(4) no silent omission (omission surfaces in metrics, not dropped).
(5) no silent clipping (length mismatch raises; deviation reported).
(6) no arbitrary renormalization (precompute table values unchanged by the audit).
(7) parent/product/bin identity preservation (audit log preserves keys).
(8) banking unchanged (a_bar/A_bar/factors untouched by audit).
(9) schema-0 branch-correction record (case label; factor field 1.0 = audit constant, not C).
(10) Method D regression — covered by the Method D battery (not here).
(11) D1SF-OFF SHA preserved — checked on the built libraries (not here).
(12) Method D binary SHA preserved — checked on the built libraries (not here).

These tests use the same in-memory synthetic Chain + decay-photon
injection pattern as :mod:`test_method_f_inventory_precompute` so they run in
any build variant without external data dependencies. The pure-metric
tests (groups 1-6) use lightweight fakes and need no chain.

한국어
------
진단 감사 모듈 검증: yield clipping 척도 (delta_Y, delta_a),
support omission 척도 (f_omit, B_omit), JSON 감사 로그 작성,
최상위 래퍼. 핵심 규율: 진단은 *측정* 하며 보정하지 않는다 — omission /
clipping 이 silent 가 아니라 감사 가능하게 표면화되고, 감사 모듈이 precompute
테이블 값을 변경하지 않음을 검증.
"""
# pragma: F-side module (diagnostics)

from __future__ import annotations

import json
from math import log
from typing import Any

import numpy as np
import pytest

import openmc
import openmc.data.decay as _decay_mod
import openmc.stats
from openmc.deplete.chain import Chain
from openmc.deplete.nuclide import (
    DecayTuple,
    FissionYieldDistribution,
    Nuclide,
    ReactionTuple,
)
from openmc.deplete.d1s_method_f_precompute import (
    PrecomputeDiagnostics,
    PrecomputeProvenance,
    PrecomputeTable,
    prepare_fission_tallies,
)
from openmc.deplete.d1s_method_f_audit import (
    ANALOG_BRANCH_CORRECTION_FACTOR,
    DEFAULT_EPS_SUPP_RESP,
    DEFAULT_EPS_SUPP_SRC,
    DEFAULT_EPS_YIELD,
    compute_library_sensitivity_decomposition,
    compute_support_omission_metrics,
    compute_yield_clipping_metrics,
    write_method_f_audit_log,
)


# -----------------------------------------------------------------------------
# Constants — canonical ENDF/B-VIII.0 3-energy grid
# -----------------------------------------------------------------------------


E_THERMAL: float = 0.0253       # [eV]
E_FAST: float = 5.0e5           # [eV]
E_HIGH: float = 1.4e7           # [eV]


def _hl_from_lambda(lam: float) -> float:
    """half-life [s] from decay constant lambda [s^-1]."""
    return log(2.0) / lam


# -----------------------------------------------------------------------------
# Decay-photon cache isolation + injection (mirrors test_method_f_inventory_precompute)
# -----------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_decay_photon_cache() -> Any:
    """Snapshot and restore the module-level decay-photon cache."""
    saved = dict(_decay_mod._DECAY_PHOTON_ENERGY)
    try:
        yield
    finally:
        _decay_mod._DECAY_PHOTON_ENERGY.clear()
        _decay_mod._DECAY_PHOTON_ENERGY.update(saved)


def _inject_photon_lines(
    nuclide: str, lines: list[tuple[float, float]]
) -> None:
    """Inject a synthetic Discrete decay-photon distribution into the cache."""
    xs = np.array([E for E, _ in lines], dtype=np.float64)
    ps = np.array([I for _, I in lines], dtype=np.float64)
    dist = openmc.stats.Discrete(xs, ps)
    _decay_mod._DECAY_PHOTON_ENERGY[nuclide] = dist


def _make_chain_minimal_two_parents() -> Chain:
    """Build a minimal 2-parent in-memory chain (U235, Pu239 + FPs).

    Identical construction to test_method_f_inventory_precompute so the audit
    propagation tests exercise the SAME precompute table the precompute suite
    validates.
    """
    chain = Chain()

    LAM_CS137 = 7.3e-10
    LAM_CS137M = 1.0e-3
    LAM_I131 = 1.0e-6
    LAM_XE135 = 2.1e-5

    def _nuc(name: str, lam: float | None) -> Nuclide:
        n = Nuclide(name)
        n.half_life = None if lam is None else _hl_from_lambda(lam)
        n.decay_energy = 0.0
        return n

    n_u235 = _nuc("U235", lam=None)
    n_u235.reactions.append(
        ReactionTuple(type="fission", target=None, Q=2.0e8,
                      branching_ratio=1.0)
    )
    n_u235.yield_data = FissionYieldDistribution({
        E_THERMAL: {"Xe135": 0.066, "Cs137": 0.062, "Cs137_m1": 0.0018,
                    "I131": 0.029},
        E_FAST:    {"Xe135": 0.060, "Cs137": 0.060, "Cs137_m1": 0.0020,
                    "I131": 0.031},
        E_HIGH:    {"Xe135": 0.040, "Cs137": 0.050, "Cs137_m1": 0.0030,
                    "I131": 0.036},
    })

    n_pu239 = _nuc("Pu239", lam=None)
    n_pu239.reactions.append(
        ReactionTuple(type="fission", target=None, Q=2.0e8,
                      branching_ratio=1.0)
    )
    n_pu239.yield_data = FissionYieldDistribution({
        E_THERMAL: {"Xe135": 0.073, "Cs137": 0.066, "I131": 0.039},
        E_FAST:    {"Xe135": 0.068, "Cs137": 0.064, "I131": 0.040},
        E_HIGH:    {"Xe135": 0.050, "Cs137": 0.055, "I131": 0.045},
    })

    n_cs137 = _nuc("Cs137", lam=LAM_CS137)
    n_cs137.decay_modes.append(
        DecayTuple(type="beta_minus", target="Ba137", branching_ratio=1.0)
    )
    n_cs137m = _nuc("Cs137_m1", lam=LAM_CS137M)
    n_cs137m.decay_modes.append(
        DecayTuple(type="it", target="Cs137", branching_ratio=1.0)
    )
    n_i131 = _nuc("I131", lam=LAM_I131)
    n_i131.decay_modes.append(
        DecayTuple(type="beta_minus", target="Xe131", branching_ratio=1.0)
    )
    n_xe135 = _nuc("Xe135", lam=LAM_XE135)
    n_xe135.decay_modes.append(
        DecayTuple(type="beta_minus", target="Cs135", branching_ratio=1.0)
    )
    n_ba137 = _nuc("Ba137", lam=None)

    for n in (n_u235, n_pu239, n_cs137, n_cs137m, n_i131, n_xe135, n_ba137):
        chain.add_nuclide(n)

    _inject_photon_lines("Cs137", [(661.7e3, 0.851)])
    _inject_photon_lines("Cs137_m1", [(661.7e3, 0.943)])
    _inject_photon_lines("I131", [(364.5e3, 0.812), (637.0e3, 0.073)])
    _inject_photon_lines("Xe135", [(249.8e3, 0.900)])

    return chain


def _build_table() -> PrecomputeTable:
    """Run the precompute on the minimal 2-parent chain.

    The run uses the production default support policy
    (``relative_complete_positive_v1``, relative cutoff 1e-15).
    """
    chain = _make_chain_minimal_two_parents()
    return prepare_fission_tallies(
        parents=["U235", "Pu239"],
        t_irr=100.0,
        cooling_times=[0.0, 60.0, 3600.0],
        chain_file=chain,
        broadcast=False,
    )


# =============================================================================
# (5+) Pure-metric tests — compute_yield_clipping_metrics
# =============================================================================


def test_yield_clipping_metric_known_value() -> None:
    """delta_Y / delta_a equal the normalized-L1-deviation boxed value.

    pre = [1,1,1,1], post = [1,1,1,0]: ||post-pre||_1 = 1, ||pre||_1 = 4
    => delta = 0.25. (Boxed equations.)
    """
    m = compute_yield_clipping_metrics(
        [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0]
    )
    assert m["delta_Y"] == pytest.approx(0.25, rel=1e-12, abs=0)
    assert m["delta_a"] == pytest.approx(0.25, rel=1e-12, abs=0)
    assert m["l1_pre"] == pytest.approx(4.0, rel=1e-12, abs=0)
    assert m["l1_abs_diff"] == pytest.approx(1.0, rel=1e-12, abs=0)


def test_yield_clipping_no_clip_is_zero() -> None:
    """Identical pre/post vectors => delta = 0, not flagged."""
    m = compute_yield_clipping_metrics([0.5, 0.3, 0.2], [0.5, 0.3, 0.2])
    assert m["delta_Y"] == 0.0
    assert m["delta_a"] == 0.0
    assert m["flagged"] == 0.0


def test_yield_clipping_flag_threshold() -> None:
    """delta_a > eps_yield => flagged = 1.0 (recommendation, NOT applied)."""
    # 1% deviation against default eps_yield = 0.5% -> flagged
    m = compute_yield_clipping_metrics(
        [100.0, 0.0], [99.0, 0.0], eps_yield=DEFAULT_EPS_YIELD
    )
    assert m["delta_a"] == pytest.approx(0.01, rel=1e-12, abs=0)
    assert m["flagged"] == 1.0
    # Below threshold -> not flagged
    m2 = compute_yield_clipping_metrics(
        [1000.0, 0.0], [999.0, 0.0], eps_yield=DEFAULT_EPS_YIELD
    )
    assert m2["delta_a"] == pytest.approx(0.001, rel=1e-12, abs=0)
    assert m2["flagged"] == 0.0


def test_no_silent_clipping_length_mismatch_raises() -> None:
    """Length mismatch raises ValueError — no silent truncation/zero-fill.

    A silent length-coercion would MASK a clipping event; the clipping audit
    requires it to be visible.
    """
    with pytest.raises(ValueError, match="equal length"):
        compute_yield_clipping_metrics([1.0, 2.0, 3.0], [1.0, 2.0])


def test_yield_clipping_does_not_mutate_inputs() -> None:
    """The metric MEASURES; it must not mutate either input vector."""
    pre = [1.0, 2.0, 3.0]
    post = [1.0, 2.0, 0.0]
    pre_copy = list(pre)
    post_copy = list(post)
    compute_yield_clipping_metrics(pre, post)
    assert pre == pre_copy, "pre-clip vector was mutated by the metric"
    assert post == post_copy, "post-clip vector was mutated by the metric"


def test_yield_clipping_zero_baseline_with_change_is_inf() -> None:
    """Zero pre-clip baseline + nonzero diff => explicit inf, not silent 0."""
    m = compute_yield_clipping_metrics([0.0, 0.0], [0.0, 1.0])
    assert m["delta_Y"] == float("inf")
    # Zero baseline + zero diff => 0 (degenerate but consistent)
    m2 = compute_yield_clipping_metrics([0.0, 0.0], [0.0, 0.0])
    assert m2["delta_Y"] == 0.0


# =============================================================================
# (1,2,4) Pure-metric tests — compute_support_omission_metrics
# =============================================================================


def test_support_omission_f_omit_known_value() -> None:
    """f_omit = sum_{omitted} a_bar / sum_{all} a_bar (boxed equation).

    These metric tests use the production default support policy
    (``relative_complete_positive_v1``): a bin is kept when its a_bar exceeds
    relative_cutoff times the sum of all a_bar. Here relative_cutoff 0.05
    (0.05 * 1.11 = 0.0555) omits only the 0.01 bin. A second set puts two
    bins exactly on the cut, all values dyadic: relative_cutoff 0.125 times
    the sum 2.0 gives the cut 0.25; the comparison is strict, so both 0.25
    bins are omitted and the 0.5 and 1.0 bins are kept: f_omit is
    0.5 / 2.0 = 0.25 exactly.
    """
    a_bar = {(1, 0): 1.0, (2, 0): 0.1, (3, 0): 0.01}
    # relative_cutoff = 0.05 omits only the 0.01 bin
    m = compute_support_omission_metrics(a_bar, None, relative_cutoff=0.05)
    assert m["f_omit"] == pytest.approx(0.01 / 1.11, rel=1e-12, abs=0)
    assert m["n_omitted"] == 1.0
    assert m["n_total"] == 3.0
    assert m["sum_a_all"] == pytest.approx(1.11, rel=1e-12, abs=0)
    # Two bins on the cut 0.125 * 2.0 = 0.25: omitted (strict comparison)
    on_cut = {(1, 0): 1.0, (2, 0): 0.5, (3, 0): 0.25, (4, 0): 0.25}
    m = compute_support_omission_metrics(on_cut, None, relative_cutoff=0.125)
    assert m["f_omit"] == 0.25
    assert m["n_omitted"] == 2.0
    assert m["support_record"]["selected_keys"] == [(1, 0), (2, 0)]


def test_b_omit_response_computed_when_proxy_supplied() -> None:
    """B_omit = sum_{omitted} a_bar * G_tilde (response-weighted bound)."""
    a_bar = {(1, 0): 1.0, (2, 0): 0.1, (3, 0): 0.01}
    g = {(1, 0): 1.0, (2, 0): 2.0, (3, 0): 5.0}
    m = compute_support_omission_metrics(a_bar, g, relative_cutoff=0.05)
    # Only (3,0) omitted (cut 0.05 * 1.11): B_omit = 0.01 * 5.0 = 0.05
    assert m["B_omit"] == pytest.approx(0.05, rel=1e-12, abs=0)


def test_b_omit_response_sentinel_when_proxy_absent() -> None:
    """No response proxy => B_omit = None and response status UNAVAILABLE.

    The precompute leaves b_omit_response = None; the audit surfaces the absence explicitly:
    B_omit and the response flag are None with response_status "UNAVAILABLE"
    (NOT silently 0.0, which would falsely imply 'no omitted response', and
    not a flag value of either sign), while the source share is still computed.
    """
    a_bar = {(1, 0): 1.0, (2, 0): 0.01}
    m = compute_support_omission_metrics(a_bar, None, relative_cutoff=0.05)
    assert m["B_omit"] is None
    assert m["flagged_resp"] is None  # rule cannot be evaluated w/o proxy
    assert m["response_status"] == "UNAVAILABLE"
    assert m["f_omit"] == pytest.approx(0.01 / 1.01, rel=1e-12, abs=0)


def test_support_omission_flags_threshold() -> None:
    """f_omit > eps_supp_src and B_omit > eps_supp_resp => flagged."""
    a_bar = {(1, 0): 1.0, (2, 0): 0.5}  # equal-ish; large omission
    g = {(1, 0): 1.0, (2, 0): 1.0}
    # relative_cutoff = 0.5 (cut 0.75) omits the 0.5 bin -> f_omit = 0.5/1.5 = 0.333 > 1%
    m = compute_support_omission_metrics(
        a_bar, g, relative_cutoff=0.5,
        eps_supp_src=DEFAULT_EPS_SUPP_SRC,
        eps_supp_resp=DEFAULT_EPS_SUPP_RESP,
    )
    assert m["flagged_src"] == 1.0
    assert m["B_omit"] == pytest.approx(0.5, rel=1e-12, abs=0)
    assert m["flagged_resp"] == 1.0


def test_support_omission_no_silent_loss_all_reported() -> None:
    """Every omitted bin is COUNTED + summed — nothing silently dropped."""
    a_bar = {(k, 0): float(k) * 1e-3 for k in range(1, 11)}  # 10 bins
    # relative_cutoff = 0.1 (cut 0.1 * 0.055 = 5.5e-3) omits bins k=1..5 (5 bins)
    m = compute_support_omission_metrics(a_bar, None, relative_cutoff=0.1)
    assert m["n_omitted"] == 5.0
    assert m["n_total"] == 10.0
    expected_omit_sum = sum(k * 1e-3 for k in range(1, 6))
    assert m["sum_a_omitted"] == pytest.approx(
        expected_omit_sum, rel=1e-12, abs=0
    )


def test_support_omission_missing_proxy_key_raises() -> None:
    """A proxy missing a coefficient key raises — no silent zero-weight."""
    a_bar = {(1, 0): 1.0, (2, 0): 0.01}
    g = {(1, 0): 1.0}  # missing (2,0)
    with pytest.raises(ValueError, match="response_proxy is missing a complete-measure key"):
        compute_support_omission_metrics(a_bar, g, relative_cutoff=0.05)


def test_support_omission_negative_a_min_raises() -> None:
    """Negative a_min is ill-defined and must raise; a_min = 0 is accepted.

    The first two calls check the legacy opt-in policy
    ``support_policy="absolute_legacy_v1"``, not the production default:
    under that policy, the policy that reads a_min, the refusal names the
    requirement a_min >= 0, and a_min = 0, the boundary of that
    requirement, is accepted. With a_min = 0 a line is kept when its a_bar
    is greater than 0: the zero line is omitted and the smallest positive
    line (5e-324) is kept, so f_omit is 0. Under the production default
    policy (``relative_complete_positive_v1``) any explicit a_min is
    refused, and the refusal names the absolute policy and relative_cutoff.
    """
    with pytest.raises(ValueError, match="requires finite a_min >= 0"):
        compute_support_omission_metrics({(1, 0): 1.0}, None, a_min=-1.0,
                                         support_policy="absolute_legacy_v1")
    zero = compute_support_omission_metrics({(1, 0): 1.0, (2, 0): 0.0, (3, 0): 5e-324}, None, a_min=0.0,
                                            support_policy="absolute_legacy_v1")
    assert zero["support_record"]["selected_keys"] == [(1, 0), (3, 0)]
    assert zero["n_omitted"] == 1
    assert zero["f_omit"] == 0.0
    with pytest.raises(ValueError, match="Explicit a_min requires "
                       "support_policy='absolute_legacy_v1'; use relative_cutoff"):
        compute_support_omission_metrics({(1, 0): 1.0}, None, a_min=-1.0)


def test_support_omission_does_not_mutate_inputs() -> None:
    """The metric must not mutate the coefficient mapping or proxy."""
    a_bar = {(1, 0): 1.0, (2, 0): 0.01}
    g = {(1, 0): 1.0, (2, 0): 5.0}
    a_bar_copy = dict(a_bar)
    g_copy = dict(g)
    compute_support_omission_metrics(a_bar, g, relative_cutoff=0.05)
    assert a_bar == a_bar_copy, "line_coefficients was mutated"
    assert g == g_copy, "response_proxy was mutated"


# =============================================================================
# (1,2,3,7) Audit-log writer — propagation + identity preservation
# =============================================================================


def _fake_table_with_diagnostics() -> PrecomputeTable:
    """Construct a minimal PrecomputeTable with hand-set diagnostics.

    Avoids the full precompute for the writer's serialization contract
    tests — exercises the per-channel census directly.
    """
    diag = PrecomputeDiagnostics()
    diag.n_lines_full = {("U235", 0.0253): 5, ("U235", 1.4e7): 5}
    diag.n_lines_supported = {("U235", 0.0253): 4, ("U235", 1.4e7): 3}
    diag.f_omit_source = {("U235", 0.0253): 0.002, ("U235", 1.4e7): 0.05}
    diag.b_omit_response = {("U235", 0.0253): None, ("U235", 1.4e7): None}
    diag.yield_clipping_placeholder = {
        ("U235", 0.0253): None, ("U235", 1.4e7): None
    }
    diag.n_negative_yields = {("U235", 0.0253): 0, ("U235", 1.4e7): 1}
    diag.missing_decay_photon_data = ["Ba137"]
    diag.stable_terminals_excluded = ["Ba137"]

    prov = PrecomputeProvenance(
        chain_file="<in-memory Chain>",
        a_min=1e-15,
        t_irr_s=100.0,
        n_cooling_times=3,
        n_parents=1,
        n_chain_nuclides=7,
        timestamp_utc="2026-05-29T00:00:00Z",
    )
    table = PrecomputeTable()
    table.parents = ["U235"]
    table.energy_grid_eV = [0.0253, 1.4e7]
    table.cooling_times_s = [0.0, 60.0, 3600.0]
    table.diagnostics = diag
    table.provenance = prov
    return table


def test_audit_log_propagates_f_omit_source(tmp_path) -> None:
    """f_omit_source from diagnostics appears verbatim in the audit log."""
    table = _fake_table_with_diagnostics()
    out = tmp_path / "audit.json"
    record = write_method_f_audit_log(table, out)
    by_channel = {
        (r["parent"], r["energy_eV"]): r for r in record["per_channel"]
    }
    assert by_channel[("U235", 0.0253)]["f_omit_source"] == 0.002
    assert by_channel[("U235", 1.4e7)]["f_omit_source"] == 0.05
    # And it is actually written to disk
    on_disk = json.loads(out.read_text(encoding="utf-8"))
    assert on_disk["per_channel"] == record["per_channel"]


def test_audit_log_b_omit_placeholder_preserved_as_null(tmp_path) -> None:
    """Precompute b_omit_response = None is written as JSON null, NOT fabricated."""
    table = _fake_table_with_diagnostics()
    out = tmp_path / "audit.json"
    record = write_method_f_audit_log(table, out)
    for r in record["per_channel"]:
        assert r["b_omit_response"] is None, (
            "the audit fabricated a b_omit_response value where the precompute left None"
        )
    on_disk = json.loads(out.read_text(encoding="utf-8"))
    for r in on_disk["per_channel"]:
        assert r["b_omit_response"] is None


def test_audit_log_yield_clipping_placeholder_preserved_as_null(
    tmp_path,
) -> None:
    """Precompute yield_clipping_placeholder = None stays null (no fabricated delta)."""
    table = _fake_table_with_diagnostics()
    out = tmp_path / "audit.json"
    record = write_method_f_audit_log(table, out)
    for r in record["per_channel"]:
        assert r["yield_clipping_placeholder"] is None, (
            "the audit fabricated a yield-clipping value where the precompute left None"
        )


def test_audit_log_preserves_parent_energy_bin_identity(tmp_path) -> None:
    """Every (parent, energy) channel key is preserved verbatim."""
    table = _fake_table_with_diagnostics()
    out = tmp_path / "audit.json"
    record = write_method_f_audit_log(table, out)
    channels = {(r["parent"], r["energy_eV"]) for r in record["per_channel"]}
    assert channels == {("U235", 0.0253), ("U235", 1.4e7)}
    # negative-yield count preserved
    by_channel = {
        (r["parent"], r["energy_eV"]): r for r in record["per_channel"]
    }
    assert by_channel[("U235", 1.4e7)]["n_negative_yields"] == 1
    assert by_channel[("U235", 0.0253)]["n_lines_full"] == 5
    assert by_channel[("U235", 0.0253)]["n_lines_supported"] == 4


def test_audit_log_records_provenance_and_shas(tmp_path) -> None:
    """SHAs + energy-grid manifest land in the provenance/energy sections."""
    table = _fake_table_with_diagnostics()
    out = tmp_path / "audit.json"
    record = write_method_f_audit_log(
        table, out,
        fy_library_sha="FY_SHA_ABC",
        chain_xml_sha="0000000000000000000000000000000000000000000000000000000000000000",
        branch_correction_case="analog",
    )
    assert record["provenance"]["fy_library_sha"] == "FY_SHA_ABC"
    assert record["provenance"]["chain_xml_sha"].startswith("00000000")
    assert record["energy_grid"]["manifest"] == "CCFE-709"  # default
    assert record["branch_correction"]["case"] == "analog"
    assert record["branch_correction"]["factor"] == ANALOG_BRANCH_CORRECTION_FACTOR
    assert record["branch_correction"]["non_analog_status"] == "DEFERRED"


def test_audit_log_refuses_incomplete_table(tmp_path) -> None:
    """A table lacking diagnostics/provenance fails fast (no partial log)."""
    out = tmp_path / "audit.json"
    with pytest.raises(AttributeError):
        write_method_f_audit_log(object(), out)
    assert not out.exists(), "An incomplete audit log was written"


# =============================================================================
# (6,8) No renormalization / banking unchanged — table read-only
# =============================================================================


def test_audit_log_does_not_mutate_precompute_table(tmp_path) -> None:
    """write_method_f_audit_log must not alter the precompute table.

    Snapshots the factors / a_bar / A_bar / sampling_cdf / diagnostics
    before and after the audit-log write and asserts bit-identity. This
    is the RENORMALIZATION_CREEP guard: the audit measures, it does not correct.
    """
    table = _build_table()

    factors_before = {k: v.copy() for k, v in table.factors.items()}
    a_bar_before = dict(table.a_bar)
    A_bar_before = dict(table.A_bar)
    cdf_before = {k: v.copy() for k, v in table.sampling_cdf.items()}
    f_omit_before = dict(table.diagnostics.f_omit_source)

    out = tmp_path / "audit.json"
    write_method_f_audit_log(table, out)

    # factors arrays bit-identical
    assert set(table.factors) == set(factors_before)
    for k in factors_before:
        np.testing.assert_array_equal(table.factors[k], factors_before[k])
    assert table.a_bar == a_bar_before
    assert table.A_bar == A_bar_before
    assert set(table.sampling_cdf) == set(cdf_before)
    for k in cdf_before:
        np.testing.assert_array_equal(table.sampling_cdf[k], cdf_before[k])
    # diagnostics f_omit unchanged (audit reads, does not recompute/alter)
    assert table.diagnostics.f_omit_source == f_omit_before


def test_metrics_do_not_renormalize_table_values(tmp_path) -> None:
    """Feeding precompute a_bar into the omission metric leaves a_bar intact.

    The metric consumes a_bar read-only; verify the precompute table's
    a_bar dict is byte-for-byte unchanged after a metric call. (No
    arbitrary renormalization after support omission.)
    """
    table = _build_table()
    a_bar_snapshot = dict(table.a_bar)

    # Build a per-channel a_bar mapping for one (alpha, E_b) and measure.
    from openmc.deplete.d1s_method_f_precompute import _zai_tuple
    u235 = _zai_tuple("U235")
    e_idx = 0
    channel = {
        (K, L): table.a_bar[(u235, K, L, e_idx)]
        for (a, K, L, eb) in table.a_bar
        if a == u235 and eb == e_idx
    }
    if channel:
        compute_support_omission_metrics(
            channel, None, a_min=table.provenance.a_min,
            support_policy=table.provenance.support_policy,
            relative_cutoff=table.provenance.relative_cutoff,
        )
    assert table.a_bar == a_bar_snapshot, (
        "precompute a_bar changed after omission metric — renormalization creep"
    )


# =============================================================================
# (1) Full-pipeline propagation: precompute -> audit log
# =============================================================================


def test_full_pipeline_f_omit_propagates_from_real_precompute(
    tmp_path,
) -> None:
    """Real precompute with a raised support cutoff -> nonzero f_omit in audit log.

    Raising the relative cutoff above the weakest line share forces some bins
    out of support; the precompute records f_omit_source > 0; the audit log must carry it.
    The run uses the production default support policy
    (``relative_complete_positive_v1``: a line is kept when its a_bar exceeds
    relative_cutoff times the a_bar sum of its (alpha, E_b)). The cutoff lies
    halfway between the two smallest line shares of a first run with the
    default cutoff, so the weakest line is omitted; the f_omit_source of each
    channel of the log equals the value the precompute records for it.
    """
    chain = _make_chain_minimal_two_parents()
    first = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[100.0],
        chain_file=chain,
        broadcast=False,
    )
    # Omit the weakest line: a cutoff between the two smallest shares of the first run
    shares = sorted({a / first.A_bar[(key[0], key[3])] for key, a in first.a_bar.items()})
    cutoff = 0.5 * (shares[0] + shares[1])
    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[100.0],
        chain_file=chain,
        relative_cutoff=cutoff,
        broadcast=False,
    )
    out = tmp_path / "audit.json"
    record = write_method_f_audit_log(table, out)
    logged = {(r["parent"], r["energy_eV"]): r["f_omit_source"] for r in record["per_channel"]}
    assert logged == table.diagnostics.f_omit_source
    # At least one channel must have a recorded (non-None) f_omit_source
    f_omits = [
        r["f_omit_source"] for r in record["per_channel"]
        if r["f_omit_source"] is not None
    ]
    assert len(f_omits) > 0, "no f_omit_source propagated from precompute"
    assert all(0.0 <= f <= 1.0 for f in f_omits), (
        "f_omit out of [0,1] — audit metric malformed"
    )
    assert any(f > 0.0 for f in f_omits), (
        "the raised cutoff omitted no line — no nonzero f_omit in the audit log"
    )


# =============================================================================
# (9) Schema-0 branch-correction record — case recorded; factor field 1.0 = audit constant, not C
# =============================================================================


def test_audit_log_records_inert_analog_factor(tmp_path) -> None:
    """A schema-0 audit log records factor 1.0 (the audit constant, not C) and status DEFERRED."""
    table = _fake_table_with_diagnostics()
    out = tmp_path / "audit.json"
    record = write_method_f_audit_log(
        table, out, branch_correction_case="analog"
    )
    assert record["branch_correction"]["factor"] == 1.0
    assert record["branch_correction"]["non_analog_status"] == "DEFERRED"


def test_top_level_wrapper_runs_full_audit(tmp_path) -> None:
    """get_method_f_audit_report runs precompute + writes audit log.

    Exercises the user-facing wrapper end-to-end: precompute
    (real), branch-correction case detection (analog for model=None), audit-log
    write. model=None requires explicit parents.
    """
    from openmc.deplete.d1s import get_method_f_audit_report
    chain = _make_chain_minimal_two_parents()
    out = tmp_path / "audit_report.json"
    record = get_method_f_audit_report(
        model=None,
        output_path=out,
        t_irr=100.0,
        cooling_times=[0.0, 100.0],
        parents=["U235"],
        chain_file=chain,
        broadcast=False,
        fy_library_sha="ENDFB80_NFY_SHA",
        chain_xml_sha="0000000000000000000000000000000000000000000000000000000000000000",
    )
    assert out.exists()
    # model=None => case label 'analog'; factor field 1.0 is the audit constant, not C
    assert record["branch_correction"]["case"] == "analog"
    assert record["branch_correction"]["factor"] == 1.0
    assert record["provenance"]["fy_library_sha"] == "ENDFB80_NFY_SHA"
    assert record["parents"] == ["U235"]


# =============================================================================
# Library-sensitivity hook — skeleton only (deferred)
# =============================================================================


def test_library_sensitivity_decomposition_is_deferred() -> None:
    """The library-sensitivity hook is a declared skeleton that raises (gated)."""
    with pytest.raises(NotImplementedError, match="skeleton only"):
        compute_library_sensitivity_decomposition()


# =============================================================================
# Thresholds present + module surface
# =============================================================================


def test_default_thresholds_match_specification() -> None:
    """Default tolerances: eps_yield=0.5%, supp_src=1%, supp_resp=0.1%."""
    assert DEFAULT_EPS_YIELD == 5.0e-3
    assert DEFAULT_EPS_SUPP_SRC == 1.0e-2
    assert DEFAULT_EPS_SUPP_RESP == 1.0e-3
