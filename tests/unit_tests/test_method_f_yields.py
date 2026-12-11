"""D1S-F Method F fission-yield data-loading verification.

Developer: Sunghwan Yun
Institution: KAERI

This unit test verifies the fission-yield module
(:mod:`openmc.deplete.d1s_method_f_yields`) semantics:

(a) ``load_fission_yields`` returns a parent-keyed, energy-keyed,
    product-keyed nested dict preserving raw chain yield values.
(b) Parent dependence is preserved (different parents -> different
    yield distributions; no inter-parent mixing).
(c) Product identity is preserved including metastable spellings
    (``Cs137_m1`` is distinct from ``Cs137``).
(d) ``interp_yields_linear_log`` matches the closed-form linear-log
    interpolation against hand-computed reference values.
(e) Out-of-grid energies clamp to the nearest endpoint (no
    extrapolation).
(f) Missing FY data raises :class:`MissingFissionYieldError`
    descriptively (no silent zero, no silent substitution).
(g) No silent normalization — raw chain values are returned verbatim.
(h) ``get_fissionable_nuclides`` (and the d1s.py wrapper
    ``get_fission_parents``) restricts to model-present, fission-
    reaction-enabled, FY-backed nuclides, sorted by ``(Z, A, m)``.
(i) Scaffold invariant: Method F is disabled by default (no automatic
    import-time activation; D1SF-OFF / Method D builds unaffected).

These tests construct a small synthetic :class:`openmc.deplete.Chain`
in-memory (no chain XML file I/O, no openmc.config dependency) so the
suite runs in any build variant without external data dependencies.

한국어
------
핵분열 수율 모듈의 의미적 정확성을 in-memory 합성 Chain 으로 검증.
parent / product / 에너지 의존성 보존, 누락 데이터 명시 보고, 보간
규칙(linear-log, out-of-grid clamp) 등을 점검.
"""
# pragma: F-side module (fission yields)

from __future__ import annotations

from math import log, isclose
from typing import Any

import pytest

import openmc
from openmc.deplete.chain import Chain
from openmc.deplete.nuclide import (
    FissionYieldDistribution,
    Nuclide,
    ReactionTuple,
)
from openmc.deplete.d1s_method_f_yields import (
    MissingFissionYieldError,
    get_fissionable_nuclides,
    interp_yields_linear_log,
    load_fission_yields,
)


# -----------------------------------------------------------------------------
# Synthetic chain fixture — three fissionable parents on the canonical
# ENDF/B-VIII.0 3-energy grid (thermal / fast / 14 MeV).
# -----------------------------------------------------------------------------


# Canonical NFY 3-energy grid points:
# thermal Maxwellian-averaged, fast spectrum-averaged ~500 keV, 14 MeV DT.
E_THERMAL: float = 0.0253          # [eV]
E_FAST: float = 5.0e5              # [eV]
E_HIGH: float = 1.4e7              # [eV]


def _make_nuclide(
    name: str,
    yields_by_E: dict[float, dict[str, float]] | None,
    fissionable: bool,
) -> Nuclide:
    """Build a synthetic chain Nuclide with optional fission + yields."""
    nuc = Nuclide(name)
    nuc.half_life = None       # treat as long-lived for the test
    nuc.decay_energy = 0.0
    if fissionable:
        # Q_value unused by the yield module; sentinel 200 MeV fission Q for realism
        nuc.reactions.append(
            ReactionTuple(type="fission", target=None, Q=2.0e8,
                          branching_ratio=1.0)
        )
    if yields_by_E is not None:
        nuc.yield_data = FissionYieldDistribution(yields_by_E)
    return nuc


@pytest.fixture
def synthetic_chain() -> Chain:
    """In-memory chain with U235, Pu239, U238, plus a non-fissionable Fe56.

    Yields are illustrative (non-physical numbers but plausible orders of
    magnitude) — they exercise the data-passthrough logic without
    introducing dependence on a real chain XML file. Distinct
    distributions across parents enforce parent dependence; presence of
    ``Cs137_m1`` exercises metastable identity preservation.
    """
    chain = Chain()

    # U-235: thermal + fast + 14 MeV grid; products incl. metastable Cs137_m1
    chain.add_nuclide(_make_nuclide(
        "U235",
        {
            E_THERMAL: {
                "Xe135":    0.066,
                "Cs137":    0.062,
                "Cs137_m1": 0.0018,
                "I131":     0.029,
            },
            E_FAST: {
                "Xe135":    0.060,
                "Cs137":    0.060,
                "Cs137_m1": 0.0020,
                "I131":     0.031,
            },
            E_HIGH: {
                "Xe135":    0.040,
                "Cs137":    0.050,
                "Cs137_m1": 0.0030,
                "I131":     0.036,
            },
        },
        fissionable=True,
    ))

    # Pu-239: different yield distribution (parent dependence)
    chain.add_nuclide(_make_nuclide(
        "Pu239",
        {
            E_THERMAL: {
                "Xe135":    0.073,
                "Cs137":    0.066,
                # No Cs137_m1 here — sparse-product case across parents
                "I131":     0.039,
            },
            E_FAST: {
                "Xe135":    0.068,
                "Cs137":    0.064,
                "I131":     0.040,
            },
            E_HIGH: {
                "Xe135":    0.050,
                "Cs137":    0.055,
                "I131":     0.045,
            },
        },
        fissionable=True,
    ))

    # U-238: fast threshold fission — no thermal data; only fast + 14 MeV
    chain.add_nuclide(_make_nuclide(
        "U238",
        {
            E_FAST: {
                "Xe135": 0.001,
                "Cs137": 0.060,
                "I131":  0.025,
            },
            E_HIGH: {
                "Xe135": 0.020,
                "Cs137": 0.058,
                "I131":  0.040,
            },
        },
        fissionable=True,
    ))

    # Fe-56 — present in model materials, has no fission reaction nor yield
    chain.add_nuclide(_make_nuclide(
        "Fe56",
        yields_by_E=None,
        fissionable=False,
    ))

    # Cm-244 — fission-reaction-enabled but FY-DATA-MISSING (chain-level
    # gap; exercises MissingFissionYieldError path)
    chain.add_nuclide(_make_nuclide(
        "Cm244",
        yields_by_E=None,
        fissionable=True,
    ))

    return chain


# -----------------------------------------------------------------------------
# (a)+(g) load_fission_yields data passthrough + no silent normalization
# -----------------------------------------------------------------------------


def test_load_fission_yields_returns_nested_dict_shape(
    synthetic_chain: Chain,
) -> None:
    """Output is ``dict[parent][E_q][product] = yield``."""
    yields = load_fission_yields(chain_file=synthetic_chain)
    assert isinstance(yields, dict)
    # U235, Pu239, U238 have yield_data; Fe56 + Cm244 do not -> excluded
    assert set(yields.keys()) == {"U235", "Pu239", "U238"}
    # Inner shape
    assert isinstance(yields["U235"], dict)
    assert isinstance(yields["U235"][E_THERMAL], dict)
    assert isinstance(yields["U235"][E_THERMAL]["Xe135"], float)


def test_load_fission_yields_preserves_raw_values_no_normalization(
    synthetic_chain: Chain,
) -> None:
    """Returned yields match the chain's FissionYieldDistribution verbatim.

    The raw value 0.066 for U235 thermal Xe135 is the value placed in the
    synthetic chain; the yield module must return EXACTLY this — no scaling, no
    renormalization to sum=2, no rounding.
    """
    yields = load_fission_yields(chain_file=synthetic_chain)
    assert yields["U235"][E_THERMAL]["Xe135"] == pytest.approx(0.066,
                                                               rel=0, abs=0)
    assert yields["U235"][E_FAST]["I131"] == pytest.approx(0.031,
                                                           rel=0, abs=0)
    assert yields["Pu239"][E_HIGH]["Cs137"] == pytest.approx(0.055,
                                                             rel=0, abs=0)


def test_load_fission_yields_parents_restriction(
    synthetic_chain: Chain,
) -> None:
    """`parents=` argument restricts output to requested set."""
    yields = load_fission_yields(chain_file=synthetic_chain,
                                 parents=["U235", "Pu239"])
    assert set(yields.keys()) == {"U235", "Pu239"}


# -----------------------------------------------------------------------------
# (b) Parent dependence preserved
# -----------------------------------------------------------------------------


def test_parent_dependence_distinct_distributions(
    synthetic_chain: Chain,
) -> None:
    """Different parents return different yield distributions (no mixing)."""
    yields = load_fission_yields(chain_file=synthetic_chain)
    # U235 vs Pu239 thermal Xe135 are distinct values
    assert yields["U235"][E_THERMAL]["Xe135"] != \
        yields["Pu239"][E_THERMAL]["Xe135"]
    # Critically: per-parent yield maps are independent dict instances
    # (mutating one does not affect another — defensive copy semantics)
    yields["U235"][E_THERMAL]["Xe135"] = 999.0
    yields_fresh = load_fission_yields(chain_file=synthetic_chain)
    assert yields_fresh["U235"][E_THERMAL]["Xe135"] == pytest.approx(0.066)


def test_parent_dependence_energy_grid_can_differ(
    synthetic_chain: Chain,
) -> None:
    """Per-parent energy grids are preserved independently.

    U238 (fast-threshold) has only fast + 14 MeV grid points (no thermal)
    while U235 has thermal + fast + 14 MeV. The yield module must reflect this verbatim.
    """
    yields = load_fission_yields(chain_file=synthetic_chain)
    assert set(yields["U235"].keys()) == {E_THERMAL, E_FAST, E_HIGH}
    assert set(yields["U238"].keys()) == {E_FAST, E_HIGH}


# -----------------------------------------------------------------------------
# (c) Metastable product identity preserved
# -----------------------------------------------------------------------------


def test_metastable_product_naming_preserved(
    synthetic_chain: Chain,
) -> None:
    """``Cs137_m1`` (metastable) is a distinct key from ``Cs137`` (ground).

    Ground/metastable index separation is required. The yield module must
    NOT collapse the m_zai metastable index into the ground state.
    """
    yields = load_fission_yields(chain_file=synthetic_chain)
    u235_thermal = yields["U235"][E_THERMAL]
    assert "Cs137" in u235_thermal
    assert "Cs137_m1" in u235_thermal
    assert u235_thermal["Cs137"] != u235_thermal["Cs137_m1"]
    # And the metastable yield is the synthetic 0.0018 verbatim
    assert u235_thermal["Cs137_m1"] == pytest.approx(0.0018, rel=0, abs=0)


# -----------------------------------------------------------------------------
# (d) linear-log interpolation correctness
# -----------------------------------------------------------------------------


def test_interp_yields_linear_log_grid_point_returns_grid_value(
    synthetic_chain: Chain,
) -> None:
    """Interpolation at an exact grid point returns the grid value."""
    yields = load_fission_yields(chain_file=synthetic_chain)
    out = interp_yields_linear_log(yields["U235"], E_THERMAL)
    assert out["Xe135"] == pytest.approx(0.066, rel=1e-12)
    assert out["I131"] == pytest.approx(0.029, rel=1e-12)


def test_interp_yields_linear_log_matches_analytic_midpoint(
    synthetic_chain: Chain,
) -> None:
    """Hand-computed linear-log midpoint matches the function output.

    For U235 Xe135 between E_THERMAL=0.0253 and E_FAST=5e5:
        Y(E_thermal) = 0.066
        Y(E_fast)    = 0.060
    Linear-log interp at any E in [E_thermal, E_fast]:
        frac = (log E - log E_thermal) / (log E_fast - log E_thermal)
        Y(E) = 0.066 + frac * (0.060 - 0.066)
    """
    yields = load_fission_yields(chain_file=synthetic_chain)
    E_test = 1.0  # [eV] — well inside [thermal, fast]
    frac = (log(E_test) - log(E_THERMAL)) / (log(E_FAST) - log(E_THERMAL))
    expected_xe135 = 0.066 + frac * (0.060 - 0.066)

    out = interp_yields_linear_log(yields["U235"], E_test)
    assert out["Xe135"] == pytest.approx(expected_xe135, rel=1e-12)


def test_interp_yields_linear_log_high_energy_midpoint(
    synthetic_chain: Chain,
) -> None:
    """1 MeV (between fast and 14 MeV) check for U235 Cs137.

    Y(E_fast) = 0.060, Y(E_high) = 0.050.
        frac = (log 1e6 - log 5e5) / (log 1.4e7 - log 5e5)
        Y(1 MeV) = 0.060 + frac * (-0.010)
    """
    yields = load_fission_yields(chain_file=synthetic_chain)
    E_test = 1.0e6
    frac = (log(E_test) - log(E_FAST)) / (log(E_HIGH) - log(E_FAST))
    expected = 0.060 + frac * (0.050 - 0.060)
    out = interp_yields_linear_log(yields["U235"], E_test)
    assert out["Cs137"] == pytest.approx(expected, rel=1e-12)


def test_interp_sparse_product_zero_at_missing_endpoint(
    synthetic_chain: Chain,
) -> None:
    """A product absent at one endpoint is treated as Y=0 there.

    Pu239 has no Cs137_m1 in any grid point in the synthetic chain. If a
    new test exercised a product present at thermal but absent at fast,
    the absent endpoint should contribute Y=0. We verify this with a
    custom in-test parent.
    """
    # Construct an artificial sparse-product yield map for the test
    parent_yields: dict[float, dict[str, float]] = {
        E_THERMAL: {"X": 0.05, "Y": 0.01},
        E_FAST:    {"X": 0.04},  # 'Y' absent at fast endpoint
    }
    # At a midpoint, X interpolates normally; Y interpolates from 0.01 -> 0.
    E_test = 100.0
    frac = (log(E_test) - log(E_THERMAL)) / (log(E_FAST) - log(E_THERMAL))
    expected_X = 0.05 + frac * (0.04 - 0.05)
    expected_Y = 0.01 + frac * (0.0 - 0.01)

    out = interp_yields_linear_log(parent_yields, E_test)
    assert out["X"] == pytest.approx(expected_X, rel=1e-12)
    assert out["Y"] == pytest.approx(expected_Y, rel=1e-12)


# -----------------------------------------------------------------------------
# (e) Out-of-grid clamps (no extrapolation)
# -----------------------------------------------------------------------------


def test_interp_below_grid_clamps_to_thermal_endpoint(
    synthetic_chain: Chain,
) -> None:
    """E < E_min returns the lowest-energy yield map verbatim."""
    yields = load_fission_yields(chain_file=synthetic_chain)
    out = interp_yields_linear_log(yields["U235"], 1.0e-5)  # cold, below thermal
    assert out["Xe135"] == pytest.approx(0.066, rel=0, abs=0)
    assert out["I131"] == pytest.approx(0.029, rel=0, abs=0)


def test_interp_above_grid_clamps_to_high_endpoint(
    synthetic_chain: Chain,
) -> None:
    """E > E_max returns the highest-energy yield map verbatim."""
    yields = load_fission_yields(chain_file=synthetic_chain)
    out = interp_yields_linear_log(yields["U235"], 1.0e8)  # 100 MeV, above grid
    assert out["Xe135"] == pytest.approx(0.040, rel=0, abs=0)
    assert out["Cs137"] == pytest.approx(0.050, rel=0, abs=0)


def test_interp_rejects_nonpositive_energy(
    synthetic_chain: Chain,
) -> None:
    """log(0) undefined; the yield module must refuse nonpositive energies explicitly."""
    yields = load_fission_yields(chain_file=synthetic_chain)
    with pytest.raises(ValueError, match="positive"):
        interp_yields_linear_log(yields["U235"], 0.0)
    with pytest.raises(ValueError, match="positive"):
        interp_yields_linear_log(yields["U235"], -1.0)


def test_interp_rejects_empty_yield_table() -> None:
    """Empty grid -> ValueError, not IndexError on internal sort."""
    with pytest.raises(ValueError, match="empty"):
        interp_yields_linear_log({}, 1.0e3)


# -----------------------------------------------------------------------------
# (f) Missing FY data — descriptive error, no silent substitution
# -----------------------------------------------------------------------------


def test_missing_fy_explicit_request_raises(
    synthetic_chain: Chain,
) -> None:
    """Cm244 has fission reaction but no yield_data -> error on explicit ask."""
    with pytest.raises(MissingFissionYieldError) as exc_info:
        load_fission_yields(chain_file=synthetic_chain,
                            parents=["U235", "Cm244"])
    assert "Cm244" in str(exc_info.value)
    assert exc_info.value.parent == "Cm244"


def test_missing_fy_unknown_parent_raises(
    synthetic_chain: Chain,
) -> None:
    """Unknown parent name -> error with parent name in message."""
    with pytest.raises(MissingFissionYieldError) as exc_info:
        load_fission_yields(chain_file=synthetic_chain,
                            parents=["Cf252"])
    assert "Cf252" in str(exc_info.value)


def test_missing_fy_auto_mode_silently_excludes() -> None:
    """When parents=None, parents without yield_data are simply excluded
    (not silently substituted, but also not raised — caller has not yet
    declared which parents they expect)."""
    chain = Chain()
    chain.add_nuclide(_make_nuclide(
        "U235",
        {E_THERMAL: {"Xe135": 0.06}},
        fissionable=True,
    ))
    chain.add_nuclide(_make_nuclide("Cm244", None, fissionable=True))
    yields = load_fission_yields(chain_file=chain)
    assert set(yields.keys()) == {"U235"}


def test_missing_fy_error_is_lookuperror_subclass() -> None:
    """MissingFissionYieldError IS-A LookupError for graceful upstream
    handling (catchable as the broader LookupError category)."""
    err = MissingFissionYieldError("Foo123")
    assert isinstance(err, LookupError)
    assert err.parent == "Foo123"


# -----------------------------------------------------------------------------
# (h) get_fissionable_nuclides / get_fission_parents
# -----------------------------------------------------------------------------


class _StubMaterial:
    """Minimal stand-in for openmc.Material exposing get_nuclides()."""

    def __init__(self, nuclides: list[str]) -> None:
        self._nuclides = nuclides

    def get_nuclides(self) -> list[str]:
        return list(self._nuclides)


class _StubModel:
    """Minimal stand-in for openmc.Model exposing _materials_by_id."""

    def __init__(self, materials: list[_StubMaterial]) -> None:
        self._materials_by_id = {i: m for i, m in enumerate(materials)}


def test_get_fissionable_nuclides_intersects_with_model(
    synthetic_chain: Chain,
) -> None:
    """Only model-present, fission-enabled, FY-backed nuclides returned."""
    model = _StubModel([
        _StubMaterial(["U235", "U238", "Fe56", "O16"]),
        _StubMaterial(["Pu239", "Cm244"]),
    ])
    result = get_fissionable_nuclides(model, chain_file=synthetic_chain)
    # U235, U238, Pu239 are all (chain-known + fissionable + FY-backed)
    # Fe56 (no fission), O16 (not in chain), Cm244 (no FY) are filtered.
    assert result == ["U235", "U238", "Pu239"]


def test_get_fissionable_nuclides_deterministic_zam_sort(
    synthetic_chain: Chain,
) -> None:
    """Sort order is (Z, A, m) — invariant across input ordering."""
    # Input the materials in reverse declaration order; result must
    # still be Z-ascending.
    model = _StubModel([
        _StubMaterial(["Pu239", "U238", "U235"]),
    ])
    result = get_fissionable_nuclides(model, chain_file=synthetic_chain)
    assert result == ["U235", "U238", "Pu239"]
    # And re-running with a different input permutation yields the same
    # ordered output -- determinism is the load-bearing property for MPI.
    model2 = _StubModel([_StubMaterial(["U238", "Pu239", "U235"])])
    assert get_fissionable_nuclides(model2, chain_file=synthetic_chain) \
        == result


def test_get_fissionable_nuclides_accepts_materials_iterable(
    synthetic_chain: Chain,
) -> None:
    """An iterable of materials (no _materials_by_id) is also accepted."""
    materials = [_StubMaterial(["U235", "Pu239"])]
    result = get_fissionable_nuclides(materials, chain_file=synthetic_chain)
    assert result == ["U235", "Pu239"]


def test_get_fission_parents_wrapper_delegates_correctly(
    synthetic_chain: Chain,
) -> None:
    """The top-level d1s.get_fission_parents wrapper matches the
    underlying helper's output (signature and semantics)."""
    from openmc.deplete.d1s import get_fission_parents
    model = _StubModel([_StubMaterial(["U235", "U238", "Pu239"])])
    direct = get_fissionable_nuclides(model, chain_file=synthetic_chain)
    via_wrapper = get_fission_parents(model, chain_file=synthetic_chain)
    assert direct == via_wrapper


# -----------------------------------------------------------------------------
# (i) Scaffold invariant — Method F default-disabled / inert if unused
# -----------------------------------------------------------------------------


def test_module_import_does_not_load_chain() -> None:
    """Importing d1s_method_f_yields must NOT eagerly load any chain XML.

    Eager load would couple the Method F builds to ``openmc.config['chain_file']``
    at import time and break tests that import openmc.deplete without
    configuring a chain (D1SF-OFF and Method D variants).
    """
    import importlib
    mod = importlib.import_module("openmc.deplete.d1s_method_f_yields")
    # Reach into the chain cache; it should not have been populated by
    # the mere act of importing the yield module.
    from openmc.deplete.chain import _CHAIN_CACHE
    cache_size_before = len(_CHAIN_CACHE)
    # Re-import does nothing
    importlib.reload(mod)
    cache_size_after = len(_CHAIN_CACHE)
    assert cache_size_before == cache_size_after


def test_pragma_marker_present_in_yields_module() -> None:
    """Grep-traceability marker for the fission-yield module."""
    from pathlib import Path
    p = (
        Path(__file__).resolve().parent.parent.parent
        / "openmc" / "deplete" / "d1s_method_f_yields.py"
    )
    text = p.read_text(encoding="utf-8")
    assert "F-side module (fission yields)" in text, (
        "yield module file missing '# pragma: F-side module (fission yields)' "
        "marker — traceability requirement."
    )


def test_pragma_marker_present_in_d1s_get_fission_parents() -> None:
    """Grep-traceability marker for the d1s.py fission-yield wrapper."""
    from pathlib import Path
    p = (
        Path(__file__).resolve().parent.parent.parent
        / "openmc" / "deplete" / "d1s.py"
    )
    text = p.read_text(encoding="utf-8")
    # The wrapper carries '# pragma: F-side module (fission yields)' on
    # the def line of get_fission_parents.
    assert "F-side module (fission yields)" in text, (
        "d1s.py missing fission-yield module pragma marker for get_fission_parents."
    )
