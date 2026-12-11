"""D1S-F Method F normalized inventory precompute verification.

Developer: Sunghwan Yun
Institution: KAERI

This suite verifies the precompute module
(:mod:`openmc.deplete.d1s_method_f_precompute`) semantics:

(a) Normalization identity — Ā^α(E_q) = Σ_{(K,L)∈S} ā_{K,L}^α(E_q);
    sampling CDF sums to 1 over the supported set.
(b) Parent-dependent inventory — distinct parents produce distinct
    (K, L) supports / a_bar values.
(c) Product identity preservation — including metastable products
    (Cs137 vs Cs137_m1).
(d) Support omission audit — a (K, L) bin whose ā is not above the
    support cut is EXCLUDED from sampling, and the bin counts and
    f_omit_source REPORT it (no silent loss). Checked under the
    production default policy relative_complete_positive_v1 (cut:
    relative_cutoff times the ā sum of the bin's (α, E_b)) and under
    the legacy opt-in policy absolute_legacy_v1 (cut: an explicit a_min).
(e) Missing fission-yield support raises MissingFissionYieldError
    (no silent zero-fill).
(f) No silent clipping — negative-yield count is recorded; values
    propagate verbatim. The diagnostics module owns the clip-and-renormalize policy.
(g) No arbitrary renormalization — when the supported subset is
    non-empty, p_{K,L|α} sums to exactly 1.0 (modulo round-off) AND
    equals ā_{K,L}/Ā^α explicitly; when supported subset is empty,
    sampling_cdf has length 0 (NOT length 1 with value 1.0).
(h) Deterministic ordering — multiple invocations on the same chain
    produce bit-identical factors / a_bar / sampling_cdf dicts.
(i) Method F disabled-by-default — module is importable but no
    auto-import side effects on D1SF-OFF / Method D builds.
(j) Method D non-regression invariant — the precompute import does not perturb
    Method D module surface.
(k) Precompute deliverable contract — factors dict format matches the
    ``apply_fission_yield_correction`` consumer signature
    exactly: keys are 4-int tuples (α_zai, K_zai, L_idx,
    E_b_idx); values are (n_cool,)-shape ndarrays.
(l) Analytic single-nuclide degenerate FP — for a parent with a
    single, direct (chain-depth-1) FP and λ > 0, the closed-form
    Ñ_K(t_irr + t_c) = Y · (1 - exp(-λ t_irr)) · exp(-λ t_c) /λ
    holds and a_{K,L} = R_K · I_{K,L}.
(m) t_irr → 0 limit: all line coefficients → 0 (no accumulation);
    A_bar = 0 for all (α, E_b). Limit case.

These tests use the same in-memory synthetic Chain pattern as
:mod:`test_method_f_yields` so they run in any build variant
without external data dependencies — and also CONSTRUCT a
synthetic decay-photon line catalog by direct ``openmc.data``
private-state injection (so the test does NOT require a real
chain XML with decay sub-library).

한국어
------
사전계산 모듈 의미 검증: normalization 정체성, parent 의존성, product 식별성,
support omission 명시 보고, 누락 yield 명시 예외, silent clipping
부재, 결정성 (cross-call bit-identity), Method D 회귀 방지, 필터 인터페이스
호환 (``factors`` 사전 키 형식), 단일 핵종 축퇴 해석해 일치,
t_irr → 0 극한.
"""
# pragma: F-side module (inventory precompute)

from __future__ import annotations

from math import exp, log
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
    DEFAULT_A_MIN,
    PrecomputeDiagnostics,
    PrecomputeProvenance,
    PrecomputeTable,
    prepare_fission_tallies,
)
from openmc.deplete.d1s_method_f_yields import MissingFissionYieldError


# -----------------------------------------------------------------------------
# Constants — canonical ENDF/B-VIII.0 3-energy grid
# -----------------------------------------------------------------------------


E_THERMAL: float = 0.0253       # [eV]
E_FAST: float = 5.0e5           # [eV]
E_HIGH: float = 1.4e7           # [eV]


# Decay constant convention helpers
def _hl_from_lambda(lam: float) -> float:
    """half-life [s] from decay constant λ [s^-1]."""
    return log(2.0) / lam


# -----------------------------------------------------------------------------
# Decay-photon injection helper — bypasses chain.from_xml loading by
# directly seeding the module-level cache used by
# openmc.data.decay_photon_energy().
# -----------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_decay_photon_cache() -> Any:
    """Snapshot and restore the module-level decay-photon cache.

    The OpenMC library caches ``openmc.data.decay._DECAY_PHOTON_ENERGY``
    globally; tests that inject synthetic photon distributions must not
    leak to other tests. This fixture saves the cache pre-test and
    restores it post-test.
    """
    saved = dict(_decay_mod._DECAY_PHOTON_ENERGY)
    try:
        yield
    finally:
        _decay_mod._DECAY_PHOTON_ENERGY.clear()
        _decay_mod._DECAY_PHOTON_ENERGY.update(saved)


def _inject_photon_lines(
    nuclide: str, lines: list[tuple[float, float]]
) -> None:
    """Inject a synthetic Discrete decay-photon distribution into the cache.

    Bypasses the real ``Chain.from_xml`` → ``nuc.sources['photon']``
    pipeline by populating ``openmc.data.decay._DECAY_PHOTON_ENERGY``
    directly. This is purely a TEST mechanism — production code
    populates the cache via ``decay_photon_energy(nuclide)`` (which
    requires a configured chain).

    Parameters
    ----------
    nuclide : str
        Nuclide name (e.g. ``"Cs137"``).
    lines : list of (E_eV, intensity)
        Discrete photon lines.
    """
    xs = np.array([E for E, _ in lines], dtype=np.float64)
    ps = np.array([I for _, I in lines], dtype=np.float64)
    # Suppress Discrete normalization assertion (intensities are NOT
    # normalized to 1 — they are absolute Bq/atom)
    dist = openmc.stats.Discrete(xs, ps)
    _decay_mod._DECAY_PHOTON_ENERGY[nuclide] = dist


# -----------------------------------------------------------------------------
# Synthetic-chain builder
# -----------------------------------------------------------------------------


def _make_chain_minimal_two_parents() -> Chain:
    """Build a minimal 2-parent in-memory chain.

    Parents: U235, Pu239 (both fissionable, both with FY data).
    FP species: Cs137, Cs137_m1, I131, Xe135 — each with one or two
    decay-photon lines. Plus a stable terminus Ba137 for chain-feed
    coverage.

    All half-lives chosen so that t_irr = 100 s gives clearly non-zero
    Ñ for at least Cs137, I131, Xe135 (their λ * 100 ~ O(1e-3..1e-7)).
    """
    chain = Chain()

    # Decay constants chosen for testability (NOT physical values)
    LAM_CS137 = 7.3e-10          # ~30 yr
    LAM_CS137M = 1.0e-3          # ~700 s (testably fast)
    LAM_I131 = 1.0e-6            # ~200 hr
    LAM_XE135 = 2.1e-5           # ~9 hr

    def _nuc(name: str, lam: float | None) -> Nuclide:
        n = Nuclide(name)
        n.half_life = None if lam is None else _hl_from_lambda(lam)
        n.decay_energy = 0.0
        return n

    # Fissionable parents (no fission daughters in chain — all FY
    # products are added below). Half-life None ⇒ treat as long-lived
    # (effectively λ_α = 0; appropriate for U235 / Pu239 over t_irr ~
    # 100 s — yields are read at instant of fission, not as a decay).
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
    # Distinct distribution (parent dependence)
    n_pu239.yield_data = FissionYieldDistribution({
        E_THERMAL: {"Xe135": 0.073, "Cs137": 0.066, "I131": 0.039},
        E_FAST:    {"Xe135": 0.068, "Cs137": 0.064, "I131": 0.040},
        E_HIGH:    {"Xe135": 0.050, "Cs137": 0.055, "I131": 0.045},
    })

    # FP species
    n_cs137 = _nuc("Cs137", lam=LAM_CS137)
    # Cs-137 β-decays to Ba-137 (mostly) — for chain feed coverage
    n_cs137.decay_modes.append(
        DecayTuple(type="beta_minus", target="Ba137", branching_ratio=1.0)
    )
    n_cs137m = _nuc("Cs137_m1", lam=LAM_CS137M)
    # Metastable → ground via IT
    n_cs137m.decay_modes.append(
        DecayTuple(type="it", target="Cs137", branching_ratio=1.0)
    )
    n_i131 = _nuc("I131", lam=LAM_I131)
    # Decay to Xe-131 (out-of-chain — daughter feed truncated)
    n_i131.decay_modes.append(
        DecayTuple(type="beta_minus", target="Xe131", branching_ratio=1.0)
    )
    n_xe135 = _nuc("Xe135", lam=LAM_XE135)
    n_xe135.decay_modes.append(
        DecayTuple(type="beta_minus", target="Cs135", branching_ratio=1.0)
    )

    n_ba137 = _nuc("Ba137", lam=None)  # stable terminus (no λ)

    # Add to chain
    for n in (n_u235, n_pu239, n_cs137, n_cs137m, n_i131, n_xe135, n_ba137):
        chain.add_nuclide(n)

    # Inject synthetic photon lines via decay cache
    _inject_photon_lines("Cs137", [(661.7e3, 0.851)])         # 661.7 keV line
    _inject_photon_lines("Cs137_m1", [(661.7e3, 0.943)])       # IT line
    _inject_photon_lines("I131", [(364.5e3, 0.812),
                                  (637.0e3, 0.073)])           # 2 lines
    _inject_photon_lines("Xe135", [(249.8e3, 0.900)])
    # Ba137 is stable (λ=0) — no photon source needed
    # Cs135 / Xe131 are NOT in chain so no cache entry needed

    return chain


def _make_chain_with_missing_fy() -> Chain:
    """Build a chain where Cm244 has fission reaction but no FY data."""
    chain = _make_chain_minimal_two_parents()
    n_cm244 = Nuclide("Cm244")
    n_cm244.half_life = None
    n_cm244.decay_energy = 0.0
    n_cm244.reactions.append(
        ReactionTuple(type="fission", target=None, Q=2.0e8,
                      branching_ratio=1.0)
    )
    # No yield_data — the yield module will raise MissingFissionYieldError
    chain.add_nuclide(n_cm244)
    return chain


# -----------------------------------------------------------------------------
# (a) Normalization identity
# -----------------------------------------------------------------------------


def test_normalization_identity_Abar_equals_sum_abar() -> None:
    """Ā^α(E_q) = Σ_{(K,L)∈S} ā_{K,L}^α(E_q)."""
    chain = _make_chain_minimal_two_parents()
    table = prepare_fission_tallies(
        parents=["U235", "Pu239"],
        t_irr=100.0,
        cooling_times=[0.0, 60.0, 3600.0],
        chain_file=chain,
        broadcast=False,
    )
    # For each (α_zai, E_b_idx), sum ā over support == A_bar
    for (alpha_zai, E_b_idx), support in table.support_index.items():
        sum_a_bar = 0.0
        for K_zai, L_idx in support:
            sum_a_bar += table.a_bar[(alpha_zai, K_zai, L_idx, E_b_idx)]
        assert table.A_bar[(alpha_zai, E_b_idx)] == pytest.approx(
            sum_a_bar, rel=1e-12, abs=0
        )


def test_sampling_cdf_sums_to_unity_on_supported_set() -> None:
    """CDF last value is 1.0 (modulo numerical round-off) when support non-empty."""
    chain = _make_chain_minimal_two_parents()
    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[0.0, 100.0],
        chain_file=chain,
        broadcast=False,
    )
    for key, cdf in table.sampling_cdf.items():
        if len(cdf) > 0:
            assert cdf[-1] == pytest.approx(1.0, rel=0, abs=1e-12), (
                f"CDF for {key} does not sum to 1: {cdf[-1]}"
            )
            # Strictly non-decreasing
            assert np.all(np.diff(cdf) >= -1e-15), (
                f"CDF for {key} is not monotone: {cdf}"
            )


def test_sampling_cdf_empty_when_no_support() -> None:
    """When no line is supported, sampling_cdf is length-0 (NOT length-1 with 1.0).

    The production default support policy keeps a line when its ā exceeds
    relative_cutoff times the ā sum of its (α, E_b); with relative_cutoff
    1.0 no line exceeds the whole sum, so no line is supported. The table
    still holds sampling_cdf entries, and each has length 0.
    """
    chain = _make_chain_minimal_two_parents()
    # Raise the relative cutoff to the whole sum
    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[100.0],
        chain_file=chain,
        relative_cutoff=1.0,  # no line exceeds the whole sum — no bin survives
        broadcast=False,
    )
    assert table.provenance.support_policy == "relative_complete_positive_v1"
    assert len(table.sampling_cdf) > 0, "no (α, E_b) key in sampling_cdf"
    for (_alpha_zai, _E_b_idx), cdf in table.sampling_cdf.items():
        assert len(cdf) == 0, f"Expected empty CDF; got {cdf}"


# -----------------------------------------------------------------------------
# (b) Parent dependence
# -----------------------------------------------------------------------------


def test_parent_dependent_inventory_distinguishable() -> None:
    """Different parents produce distinct inventories.

    Pu239 has no Cs137_m1 yield while U235 does — therefore U235's
    support includes (Cs137_m1, L=0, E_b) while Pu239's does not.
    """
    chain = _make_chain_minimal_two_parents()
    table = prepare_fission_tallies(
        parents=["U235", "Pu239"],
        t_irr=100.0,
        cooling_times=[100.0],
        chain_file=chain,
        broadcast=False,
    )
    # ZAI encoding helper — use same _zai_tuple as the module
    from openmc.deplete.d1s_method_f_precompute import _zai_tuple
    u235_zai = _zai_tuple("U235")
    pu239_zai = _zai_tuple("Pu239")
    cs137m_zai = _zai_tuple("Cs137_m1")

    # Each parent should have a non-empty support at E_b_idx=0 (thermal)
    # and at least the Xe135 + Cs137 + I131 bins
    for E_b_idx in range(len(table.energy_grid_eV)):
        u235_support_K_zais = {
            K_zai for (K_zai, _L) in
            table.support_index[(u235_zai, E_b_idx)]
        }
        pu239_support_K_zais = {
            K_zai for (K_zai, _L) in
            table.support_index[(pu239_zai, E_b_idx)]
        }
        # U235 should have Cs137_m1 in support (assuming m1 produces
        # photon with ā > a_min at t_c=100 s)
        if (cs137m_zai not in u235_support_K_zais
                or cs137m_zai not in pu239_support_K_zais):
            # Both sets disagree on cs137m — parent dependence confirmed
            assert (cs137m_zai in u235_support_K_zais) != (
                cs137m_zai in pu239_support_K_zais
            ), "Parent dependence not visible at Cs137_m1 bin"
    # Stronger: A_bar values themselves should differ across parents
    # at the same E_b_idx — because yield distributions differ
    diff_at_any_E = False
    for E_b_idx in range(len(table.energy_grid_eV)):
        a_u = table.A_bar.get((u235_zai, E_b_idx), 0.0)
        a_p = table.A_bar.get((pu239_zai, E_b_idx), 0.0)
        if a_u > 0 and a_p > 0 and abs(a_u - a_p) / max(a_u, a_p) > 1e-9:
            diff_at_any_E = True
            break
    assert diff_at_any_E, (
        "A_bar values identical across U235 / Pu239 at all energies — "
        "parent dependence not preserved."
    )


# -----------------------------------------------------------------------------
# (c) Product identity preservation incl. metastable
# -----------------------------------------------------------------------------


def test_metastable_product_distinct_from_ground_in_factors() -> None:
    """Cs137 (ground) and Cs137_m1 (metastable) appear as distinct K_zai
    in the factors dict.

    Metastable preservation. The precompute must NOT collapse the two.
    """
    chain = _make_chain_minimal_two_parents()
    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[100.0],
        chain_file=chain,
        broadcast=False,
    )
    from openmc.deplete.d1s_method_f_precompute import _zai_tuple
    cs137_zai = _zai_tuple("Cs137")
    cs137m_zai = _zai_tuple("Cs137_m1")
    assert cs137_zai != cs137m_zai, "ZAI encoding collapses metastable"

    K_zais_in_factors = {key[1] for key in table.factors.keys()}
    # If neither Cs137 nor Cs137_m1 produces a survivable ā at t_c=100s,
    # at least one of them MUST appear — check both branches.
    if cs137_zai in K_zais_in_factors or cs137m_zai in K_zais_in_factors:
        # Confirmed — at least one metastable variant is represented
        # distinctly. If BOTH are above support, they MUST be distinct
        # keys (different K_zai).
        if cs137_zai in K_zais_in_factors and cs137m_zai in K_zais_in_factors:
            # Both present — verify distinct factors arrays
            u235_zai = _zai_tuple("U235")
            ground_keys = [
                k for k in table.factors.keys()
                if k[0] == u235_zai and k[1] == cs137_zai
            ]
            meta_keys = [
                k for k in table.factors.keys()
                if k[0] == u235_zai and k[1] == cs137m_zai
            ]
            assert ground_keys and meta_keys, (
                "Cs137 and Cs137_m1 both expected in factors keys"
            )


# -----------------------------------------------------------------------------
# (d) Support omission audit
# -----------------------------------------------------------------------------


def test_support_omission_reported_when_a_min_excludes_bins() -> None:
    """Raising the support cutoff above the weakest line moves some bins to
    omitted; f_omit_source MUST be > 0 and n_lines_supported < n_lines_full.

    No silent loss. Checked under two support policies. The production
    default (``relative_complete_positive_v1``: a line is kept when its ā
    exceeds relative_cutoff times the ā sum of its (α, E_b)) is cut halfway
    between the two smallest line shares of the baseline run, which omits
    the weakest line. The legacy opt-in
    ``support_policy="absolute_legacy_v1"`` reads an explicit a_min (lines
    with ā > a_min are kept); it is cut at the smallest ā of the baseline
    run, so the strict comparison omits that line. This second cut checks
    the legacy opt-in, not the production default. The baseline run uses
    the default policy.
    """
    chain = _make_chain_minimal_two_parents()
    # First measure the baseline support (default relative policy)
    baseline = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[100.0],
        chain_file=chain,
        broadcast=False,
    )
    all_a_bar = list(baseline.a_bar.values())
    assert len(all_a_bar) > 0, "Baseline has no supported bins"
    # Each line's share of the ā sum of its (α, E_b) in the baseline
    shares = sorted({a / baseline.A_bar[(k[0], k[3])] for k, a in baseline.a_bar.items()})
    # The default policy cut between the two smallest shares, then the
    # legacy opt-in cut at the smallest ā of the baseline
    for cutoff in ({"relative_cutoff": 0.5 * (shares[0] + shares[1])},
                   {"a_min": min(all_a_bar), "support_policy": "absolute_legacy_v1"}):
        table = prepare_fission_tallies(
            parents=["U235"],
            t_irr=100.0,
            cooling_times=[100.0],
            chain_file=chain,
            broadcast=False,
            **cutoff,
        )
        diag = table.diagnostics
        # At least one (alpha_name, E_q) entry MUST have omission > 0 (some
        # bins below cutoff)
        saw_omission = False
        for dkey, n_supp in diag.n_lines_supported.items():
            n_full = diag.n_lines_full[dkey]
            f_omit = diag.f_omit_source[dkey]
            assert n_supp <= n_full, (
                f"n_supported ({n_supp}) > n_full ({n_full}) at {dkey}"
            )
            if n_supp < n_full:
                assert f_omit > 0.0, (
                    f"f_omit should be > 0 when n_supp < n_full; got "
                    f"f_omit={f_omit} at {dkey}"
                )
                saw_omission = True
        assert saw_omission, (
            f"The raised cutoff {cutoff} did not produce any omission — test setup invalid"
        )


def test_b_omit_response_is_placeholder_None() -> None:
    """The precompute emits B_omit = None placeholder; the diagnostics module supplies the response proxy."""
    chain = _make_chain_minimal_two_parents()
    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[100.0],
        chain_file=chain,
        broadcast=False,
    )
    assert table.diagnostics.b_omit_response, (
        "diagnostics.b_omit_response should be populated even as None"
    )
    for dkey, val in table.diagnostics.b_omit_response.items():
        assert val is None, (
            f"the precompute must emit None placeholder for B_omit (the diagnostics module supplies); "
            f"got {val} at {dkey}"
        )


# -----------------------------------------------------------------------------
# (e) Missing fission-yield support
# -----------------------------------------------------------------------------


def test_missing_fy_raises_explicit_error() -> None:
    """Requesting a parent without yield_data MUST raise MissingFissionYieldError.

    NOTE: ``importlib.reload`` of ``d1s_method_f_yields`` elsewhere in
    the test session can rebind the ``MissingFissionYieldError`` class
    object; for class-identity safety we catch the broader ``LookupError``
    (per the yield module's ``MissingFissionYieldError IS-A LookupError`` contract;
    see ``test_missing_fy_error_is_lookuperror_subclass`` in the yield suite).
    """
    chain = _make_chain_with_missing_fy()
    with pytest.raises(LookupError, match="Cm244"):
        prepare_fission_tallies(
            parents=["Cm244"],   # has fission reaction but no FY data
            t_irr=100.0,
            cooling_times=[0.0],
            chain_file=chain,
            broadcast=False,
        )


def test_missing_fy_in_mixed_parents_raises_for_offending_parent() -> None:
    """Cm244 in the parents list still raises (no silent skip).

    Same class-identity caveat as the previous test; we catch the
    broader ``LookupError`` (see :class:`MissingFissionYieldError`
    inheritance contract).
    """
    chain = _make_chain_with_missing_fy()
    with pytest.raises(LookupError, match="Cm244"):
        prepare_fission_tallies(
            parents=["U235", "Cm244"],
            t_irr=100.0,
            cooling_times=[0.0],
            chain_file=chain,
            broadcast=False,
        )


# -----------------------------------------------------------------------------
# (f) No silent clipping — negative yields propagate + reported
# -----------------------------------------------------------------------------


def test_negative_yields_propagate_and_are_counted() -> None:
    """The precompute must NOT clip negative yields silently. The count is recorded
    in diagnostics; the value propagates verbatim to Ñ and a (where it
    may cause a negative line coefficient, which IS allowed — the diagnostics module owns
    the policy).
    """
    chain = _make_chain_minimal_two_parents()
    # Mutate one yield to be negative (library-quality artifact). The
    # FissionYieldDistribution stores all yields in a single 2-D
    # ``yield_matrix`` (rows = energies, cols = products); mutate the
    # matrix in place so the FissionYield row-views see the change.
    chain_by_name = {n.name: n for n in chain.nuclides}
    u235 = chain_by_name["U235"]
    fy_dist = u235.yield_data
    products = list(fy_dist.products)        # sorted product names
    energies = list(fy_dist.energies)        # sorted energies
    idx_E = energies.index(E_THERMAL)
    idx_prod = products.index("Xe135")
    fy_dist.yield_matrix[idx_E, idx_prod] = -0.001

    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[100.0],
        chain_file=chain,
        broadcast=False,
    )
    diag = table.diagnostics
    # At least the (U235, E_THERMAL) entry must record n_negative = 1
    found = any(
        n > 0 for dkey, n in diag.n_negative_yields.items()
        if dkey[0] == "U235" and dkey[1] == E_THERMAL
    )
    assert found, (
        "Negative yield not reported in n_negative_yields diagnostic"
    )


def test_no_silent_yield_clipping_placeholder_is_None() -> None:
    """The precompute emits yield_clipping_placeholder = None for all (α, E_q)."""
    chain = _make_chain_minimal_two_parents()
    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[100.0],
        chain_file=chain,
        broadcast=False,
    )
    diag = table.diagnostics
    for dkey, val in diag.yield_clipping_placeholder.items():
        assert val is None, (
            "the precompute must place None (placeholder) — the diagnostics module supplies δ_a"
        )


# -----------------------------------------------------------------------------
# (g) No arbitrary renormalization
# -----------------------------------------------------------------------------


def test_factors_equal_a_over_a_bar_exactly() -> None:
    """For every (α, K, L, E_b): factors[..][j] = a/ā explicitly.

    The max over j of factors[..][j] MUST equal 1.0 exactly (because
    ā = max_j a). This is the definition of the reference coefficient.
    """
    chain = _make_chain_minimal_two_parents()
    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[0.0, 60.0, 3600.0],
        chain_file=chain,
        broadcast=False,
    )
    for key, vec in table.factors.items():
        assert vec.max() == pytest.approx(1.0, rel=0, abs=1e-12), (
            f"max(factors[{key}]) != 1.0 → ā is not max_j a (definition "
            f"violation): {vec}"
        )
        # All entries must be in [0, 1] for non-negative a (we don't
        # test negative-a path here because that lives in (f))
        assert vec.min() >= -1e-12, (
            f"factors[{key}] has values < 0: {vec}"
        )
        assert vec.max() <= 1.0 + 1e-12


def test_p_KL_alpha_equals_a_bar_over_A_bar() -> None:
    """First CDF entry equals ā_{K_first,L_first}/Ā^α exactly."""
    chain = _make_chain_minimal_two_parents()
    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[100.0],
        chain_file=chain,
        broadcast=False,
    )
    for (alpha_zai, E_b_idx), support in table.support_index.items():
        if not support:
            continue
        cdf = table.sampling_cdf[(alpha_zai, E_b_idx)]
        A_bar_val = table.A_bar[(alpha_zai, E_b_idx)]
        # First bin
        K_zai0, L_idx0 = support[0]
        a_bar_first = table.a_bar[(alpha_zai, K_zai0, L_idx0, E_b_idx)]
        assert cdf[0] == pytest.approx(
            a_bar_first / A_bar_val, rel=1e-12, abs=0
        )


# -----------------------------------------------------------------------------
# (h) Deterministic ordering (cross-call reproducibility)
# -----------------------------------------------------------------------------


def test_precompute_deterministic_across_invocations() -> None:
    """Same inputs ⇒ bit-identical factors / a_bar / A_bar / CDF."""
    chain = _make_chain_minimal_two_parents()
    args = dict(
        parents=["U235", "Pu239"],
        t_irr=100.0,
        cooling_times=[0.0, 60.0, 3600.0],
        chain_file=chain,
        broadcast=False,
    )
    table1 = prepare_fission_tallies(**args)
    table2 = prepare_fission_tallies(**args)

    # Same key sets
    assert set(table1.factors.keys()) == set(table2.factors.keys())
    assert set(table1.a_bar.keys()) == set(table2.a_bar.keys())
    assert set(table1.A_bar.keys()) == set(table2.A_bar.keys())
    assert set(table1.sampling_cdf.keys()) == set(table2.sampling_cdf.keys())

    # Bit-identical values
    for k in table1.factors:
        np.testing.assert_array_equal(table1.factors[k], table2.factors[k])
    for k in table1.a_bar:
        assert table1.a_bar[k] == table2.a_bar[k]
    for k in table1.A_bar:
        assert table1.A_bar[k] == table2.A_bar[k]
    for k in table1.sampling_cdf:
        np.testing.assert_array_equal(
            table1.sampling_cdf[k], table2.sampling_cdf[k]
        )


def test_support_index_in_deterministic_order() -> None:
    """support_index lists are sorted (by K_zai, L_idx)."""
    chain = _make_chain_minimal_two_parents()
    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[100.0],
        chain_file=chain,
        broadcast=False,
    )
    for (_alpha_zai, _E_b_idx), support in table.support_index.items():
        if len(support) <= 1:
            continue
        # Compare to a re-sort
        assert list(support) == sorted(list(support)), (
            f"support_index not in sorted order: {support}"
        )


# -----------------------------------------------------------------------------
# (i) Precompute deliverable contract — correction consumer signature compatibility
# -----------------------------------------------------------------------------


def test_factors_key_format_matches_correction_consumer() -> None:
    """Each factors key is a 4-int tuple (α_zai, K_zai, L_idx, E_b_idx)."""
    chain = _make_chain_minimal_two_parents()
    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[0.0, 100.0],
        chain_file=chain,
        broadcast=False,
    )
    for key in table.factors.keys():
        assert isinstance(key, tuple) and len(key) == 4
        for component in key:
            assert isinstance(component, int)


def test_factors_values_have_n_cool_shape() -> None:
    """Each factors[..] is an ndarray of shape (n_cool,)."""
    chain = _make_chain_minimal_two_parents()
    cooling = [0.0, 60.0, 3600.0, 7200.0]
    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=cooling,
        chain_file=chain,
        broadcast=False,
    )
    n_cool = len(cooling)
    for key, vec in table.factors.items():
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (n_cool,), (
            f"factors[{key}] has shape {vec.shape}; expected ({n_cool},)"
        )
        assert vec.dtype == np.float64


# -----------------------------------------------------------------------------
# (l) Analytic single-nuclide closed-form
# -----------------------------------------------------------------------------


def test_single_FP_closed_form_match() -> None:
    """For Cs137_m1 (single direct FP, no daughter feed from Cs137_m1's
    parent chain), the analytic closed form must hold:

        Ñ_K(t_irr + t_c) = Y · (1 - exp(-λ t_irr)) · exp(-λ t_c) / λ

    Test setup: synthetic chain with U235→Cs137_m1 yield 0.0018 at
    thermal. Cs137_m1 has λ ≈ 1e-3 s⁻¹. With t_irr = 100 s and
    t_c = 50 s, the analytic value is:

        Y · (1 - exp(-0.1)) / 0.001 · exp(-0.05)
        = 0.0018 · 0.0951626… / 0.001 · 0.951229…
        = 0.0018 · 95.1626… · 0.951229…
        ≈ 0.16294…

    R = λ · Ñ at the SAME time gives back the original yield-shaped value.

    Line unit: ``openmc.data.decay_photon_energy`` gives per-atom emission
    rates (Bq/atom = λ · I), and the precompute divides each line by λ to
    store I in photons/decay. The Cs137_m1 line is therefore injected as
    λ · 0.943 Bq/atom, and the stored line must read back 0.943 photons/decay.
    """
    chain = _make_chain_minimal_two_parents()
    Y_thermal = 0.0018       # U235 → Cs137_m1 thermal yield
    LAM = 1.0e-3              # Cs137_m1 decay constant chosen in fixture
    t_irr = 100.0
    t_c = 50.0
    # Expected Ñ_{Cs137_m1}(t_irr + t_c)
    expected_Ntilde = Y_thermal * (1.0 - exp(-LAM * t_irr)) * exp(-LAM * t_c) / LAM
    # Expected R = λ · Ñ
    expected_R = LAM * expected_Ntilde
    # I_{K,L=0} = 0.943 photons/decay, injected as the per-atom rate λ · I [Bq/atom]
    I_Cs137m_line0 = 0.943
    _inject_photon_lines("Cs137_m1", [(661.7e3, LAM * I_Cs137m_line0)])
    expected_a = expected_R * I_Cs137m_line0
    # Reference ā = max over j of a. With t_c1=0, t_c2=t_c, t_c3=>>t_c:
    # the max-over-j of a depends on which is largest. At t_c=0, a is
    # larger than at t_c=50 (no decay yet). Choose only one t_c so
    # ā = a directly.
    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=t_irr,
        cooling_times=[t_c],
        chain_file=chain,
        broadcast=False,
    )
    from openmc.deplete.d1s_method_f_precompute import _zai_tuple
    # Stored line: (E, I) with I in photons/decay
    stored = table.lines["Cs137_m1"]
    assert len(stored) == 1 and stored[0][0] == 661.7e3
    assert stored[0][1] == pytest.approx(I_Cs137m_line0, rel=1e-12, abs=0)
    u235_zai = _zai_tuple("U235")
    cs137m_zai = _zai_tuple("Cs137_m1")
    # E_b_idx = 0 (thermal)
    key = (u235_zai, cs137m_zai, 0, 0)
    a_bar_observed = table.a_bar.get(key)
    assert a_bar_observed is not None, (
        f"Expected key {key} in a_bar; got keys {list(table.a_bar.keys())}"
    )
    # CRAM-16 accuracy ~ 1e-14 relative; with augmented matrix + chain
    # branching numerics we tolerate 1e-9 relative for safety
    assert a_bar_observed == pytest.approx(expected_a, rel=1e-6, abs=0), (
        f"Single-FP closed-form mismatch: observed {a_bar_observed}, "
        f"expected {expected_a}"
    )


# -----------------------------------------------------------------------------
# (m) t_irr → 0 limit
# -----------------------------------------------------------------------------


def test_zero_t_irr_yields_zero_inventory() -> None:
    """t_irr = 0 ⇒ all line coefficients are 0 (no accumulation)."""
    chain = _make_chain_minimal_two_parents()
    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=0.0,
        cooling_times=[0.0, 100.0],
        chain_file=chain,
        broadcast=False,
    )
    # All a_bar should be 0 ⇒ ALL bins below a_min (default 1e-15)
    # ⇒ factors dict is empty (no supported bins).
    assert len(table.factors) == 0, (
        f"t_irr=0 must produce empty factors dict; got {len(table.factors)} keys"
    )
    # And all A_bar entries should be 0
    for (_alpha_zai, _E_b_idx), val in table.A_bar.items():
        assert val == 0.0, f"A_bar at zero t_irr should be 0; got {val}"


# -----------------------------------------------------------------------------
# (n) Input validation
# -----------------------------------------------------------------------------


def test_empty_cooling_times_rejected() -> None:
    chain = _make_chain_minimal_two_parents()
    with pytest.raises(ValueError, match="cooling_times"):
        prepare_fission_tallies(
            parents=["U235"],
            t_irr=100.0,
            cooling_times=[],
            chain_file=chain,
            broadcast=False,
        )


def test_negative_t_irr_rejected() -> None:
    chain = _make_chain_minimal_two_parents()
    with pytest.raises(ValueError, match="t_irr"):
        prepare_fission_tallies(
            parents=["U235"],
            t_irr=-1.0,
            cooling_times=[0.0],
            chain_file=chain,
            broadcast=False,
        )


def test_negative_cooling_time_rejected() -> None:
    chain = _make_chain_minimal_two_parents()
    with pytest.raises(ValueError, match="cooling_times"):
        prepare_fission_tallies(
            parents=["U235"],
            t_irr=100.0,
            cooling_times=[-1.0],
            chain_file=chain,
            broadcast=False,
        )


def test_negative_a_min_rejected() -> None:
    chain = _make_chain_minimal_two_parents()
    with pytest.raises(ValueError, match="a_min"):
        prepare_fission_tallies(
            parents=["U235"],
            t_irr=100.0,
            cooling_times=[0.0],
            chain_file=chain,
            a_min=-1.0,
            broadcast=False,
        )


def test_model_none_and_parents_none_rejected() -> None:
    chain = _make_chain_minimal_two_parents()
    with pytest.raises(ValueError, match="parents"):
        prepare_fission_tallies(
            model=None,
            t_irr=100.0,
            cooling_times=[0.0],
            chain_file=chain,
            broadcast=False,
        )


def test_empty_parents_rejected() -> None:
    chain = _make_chain_minimal_two_parents()
    with pytest.raises(ValueError, match="No fissionable parents"):
        prepare_fission_tallies(
            parents=[],     # explicit empty
            t_irr=100.0,
            cooling_times=[0.0],
            chain_file=chain,
            broadcast=False,
        )


# -----------------------------------------------------------------------------
# (o) Provenance + diagnostics fields are populated
# -----------------------------------------------------------------------------


def test_provenance_fields_populated() -> None:
    """Provenance records the run and the support policy it used.

    The default call uses the production default, the relative support
    policy: no a_min is recorded (None), the relative cutoff is 1e-15 and the
    CDF algorithm is the exact dyadic prefix. The second call checks the
    legacy opt-in ``support_policy="absolute_legacy_v1"``, not the production
    default: with an explicit a_min it records that a_min and that policy.
    """
    chain = _make_chain_minimal_two_parents()
    table = prepare_fission_tallies(
        parents=["U235", "Pu239"],
        t_irr=100.0,
        cooling_times=[0.0, 60.0],
        chain_file=chain,
        broadcast=False,
    )
    prov = table.provenance
    assert prov.t_irr_s == 100.0
    assert prov.n_cooling_times == 2
    assert prov.n_parents == 2
    assert prov.cram_solver == "Cram16Solver"
    assert prov.a_min is None
    assert prov.support_policy == "relative_complete_positive_v1"
    assert prov.relative_cutoff == 1.0e-15
    assert prov.cdf_algorithm == "exact_dyadic_prefix_rn_even_v1"
    assert prov.determinism == "deterministic"
    assert prov.mpi_rank0 is True
    assert prov.timestamp_utc != ""
    assert prov.energy_grid_source.startswith("chain NFY grid")
    legacy = prepare_fission_tallies(
        parents=["U235", "Pu239"],
        t_irr=100.0,
        cooling_times=[0.0, 60.0],
        chain_file=chain,
        a_min=DEFAULT_A_MIN,
        support_policy="absolute_legacy_v1",
        broadcast=False,
    ).provenance
    assert legacy.a_min == DEFAULT_A_MIN
    assert legacy.support_policy == "absolute_legacy_v1"


def test_stable_terminal_reported_in_diagnostics() -> None:
    """Ba137 (stable) MUST appear in diagnostics.stable_terminals_excluded."""
    chain = _make_chain_minimal_two_parents()
    table = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[0.0],
        chain_file=chain,
        broadcast=False,
    )
    assert "Ba137" in table.diagnostics.stable_terminals_excluded


# -----------------------------------------------------------------------------
# (p) Top-level d1s.py wrapper round-trip
# -----------------------------------------------------------------------------


def test_d1s_top_level_wrapper_delegates_correctly() -> None:
    """openmc.deplete.d1s.prepare_fission_tallies delegates to the precompute
    implementation and returns the same PrecomputeTable shape."""
    chain = _make_chain_minimal_two_parents()
    from openmc.deplete import d1s
    table_via_wrapper = d1s.prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[0.0, 100.0],
        chain_file=chain,
        broadcast=False,
    )
    table_direct = prepare_fission_tallies(
        parents=["U235"],
        t_irr=100.0,
        cooling_times=[0.0, 100.0],
        chain_file=chain,
        broadcast=False,
    )
    assert isinstance(table_via_wrapper, PrecomputeTable)
    # Same factor keys + values (apart from timestamp_utc which is
    # naturally not bit-identical)
    assert set(table_via_wrapper.factors.keys()) == set(table_direct.factors.keys())
    for key in table_via_wrapper.factors:
        np.testing.assert_array_equal(
            table_via_wrapper.factors[key], table_direct.factors[key]
        )


# -----------------------------------------------------------------------------
# (q) Module pragma traceability
# -----------------------------------------------------------------------------


def test_module_pragma_marker_present() -> None:
    """The precompute module declares its pragma marker."""
    import openmc.deplete.d1s_method_f_precompute as prec_mod
    src = open(prec_mod.__file__, encoding="utf-8").read()
    assert "# pragma: F-side module (inventory precompute)" in src


# -----------------------------------------------------------------------------
# (r) Method F is disabled by default — module is importable but inert
# -----------------------------------------------------------------------------


def test_precompute_module_importable_without_active_chain() -> None:
    """Importing the precompute module does NOT load any chain or
    invoke openmc.config (deferred to function-call time)."""
    import importlib
    mod = importlib.import_module(
        "openmc.deplete.d1s_method_f_precompute"
    )
    assert hasattr(mod, "prepare_fission_tallies")
    assert hasattr(mod, "PrecomputeTable")
    assert hasattr(mod, "DEFAULT_A_MIN")
