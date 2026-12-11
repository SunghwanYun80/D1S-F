"""Precompute producer-route checks against independent small-network solutions.

Developer: Sunghwan Yun
Institution: KAERI

한국어: 실제 생성 경로를 해석해 및 독립 밀집행렬 지수와 비교한다.
Technical tolerances frozen before first target evaluation; no physics-acceptance criterion.
"""
import math

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp

import openmc
from openmc.deplete import Chain, Nuclide
from openmc.deplete.nuclide import DecayTuple, ReactionTuple, FissionYieldDistribution
from openmc.deplete.d1s_method_f_precompute import (
    normalized_inventory_segment, prepare_unified_tallies,
    evaluate_correction_factors, _build_decay_matrix,
)
from openmc.deplete.d1s_unified_history import (
    HistoryInput, HistoryNotReadyError, generate_predictive_history,
)

RTOL = 2e-11
ATOL = 2e-13
ROOTS = (("U235", 18, 0), ("Co59", 102, 0))


def records():
    """Declared synthetic candidate data provenance. / 합성 후보 입력 출처."""
    return {"origin": "candidate", "scope_id": "material:test",
            "producer_path": __file__, "producer_revision": "unit-test-revision",
            "inputs": [{"path": __file__, "revision": "unit-test-revision"}],
            "units": {"inventory": "atoms", "coefficient": "1/s", "rate": "events/s"},
            "parent_basis": ["U235", "Co59"]}


def test_segment_carries_state_and_nonconstant_source():
    """Segment-wise irradiation differs from average source and discarded state. / 순차성 검증."""
    a = sp.csr_matrix([[-1.]])
    result = normalized_inventory_segment(a, np.array([2.]), 1., .4, np.array([3.]))
    result = normalized_inventory_segment(a, np.array([2.]), 4., .6, result)
    expected = (3*math.exp(-.4)+2*(1-math.exp(-.4)))*math.exp(-.6)+8*(1-math.exp(-.6))
    np.testing.assert_allclose(result, [expected], rtol=RTOL, atol=ATOL)
    averaged = 3*math.exp(-1)+5.6*(1-math.exp(-1))
    assert abs(result[0]-averaged) > .1
    np.testing.assert_array_equal(normalized_inventory_segment(a, np.array([2.]), 1, 0, result), result)


def test_predictive_multiroot_history_and_restored_rates():
    """Candidate rates and per-root denominators. / 루트별 정규화."""
    matrix = np.array([[-.3, 0], [.3, -.1]])
    inventory = {"U235": 8., "Co59": 2.}
    coeffs = {ROOTS[0]: [2., 1., 3.], ROOTS[1]: [.5, 4., 2.]}
    refs = {ROOTS[0]: 16., ROOTS[1]: 1.}
    edges = [0., .2, .7, 1.5]
    h = generate_predictive_history(inventory, sp.csr_matrix(matrix), coeffs, edges, ROOTS, refs, records())
    for root, row in zip(ROOTS, (0, 1)):
        expected = [(scipy.linalg.expm(matrix*t) @ [8., 2.])[row]*c
                    for t, c in zip(edges[:-1], coeffs[root])]
        np.testing.assert_allclose(h.rates_per_s[root], expected, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(h.shapes(ROOTS)[root], np.array(expected)/refs[root], rtol=RTOL, atol=ATOL)
    assert h.scope_id == "material:test" and h.mode == "predictive"


def small_chain(monkeypatch):
    """Reconverging decay paths and independent-yield seeds. / 재합류 사슬."""
    chain = Chain()
    for name, lam in [("U235", 0), ("Co59", 0), ("Co60", 1),
                      ("Ni60", 2), ("Cu60", 3), ("Zn60", 0)]:
        nuc = Nuclide(name)
        if lam:
            nuc.half_life = math.log(2)/lam
        chain.nuclides.append(nuc)
    by = {n.name: n for n in chain.nuclides}
    by["Co59"].reactions = [ReactionTuple("(n,gamma)", "Co60", 0, .25),
                              ReactionTuple("(n,gamma)", "Ni60", 0, .75)]
    by["U235"].reactions = [ReactionTuple("fission", None, 0, 1)]
    by["U235"].yield_data = FissionYieldDistribution({1.: {"Co60": 1.2, "Ni60": .8}})
    by["Co60"].decay_modes = [DecayTuple("beta-", "Ni60", .4), DecayTuple("beta-", "Cu60", .6)]
    by["Ni60"].decay_modes = [DecayTuple("beta-", "Cu60", 1)]
    by["Cu60"].decay_modes = [DecayTuple("beta-", "Zn60", 1)]
    for nuc in chain.nuclides:
        if nuc.half_life is not None:
            lam = math.log(2)/nuc.half_life
            nuc.sources["photon"] = openmc.stats.Discrete([1e5, 2e5], [lam, .5*lam])
    # A unified explicit-chain calculation must not consult the global cache.
    def wrong_global_source(name):
        raise AssertionError("Explicit chain photon source was bypassed")
    monkeypatch.setattr(openmc.data, "decay_photon_energy", wrong_global_source)
    return chain


def test_unified_actual_table_both_channels_all_paths_and_frozen_basis(monkeypatch):
    """Full producer route (both channels, all paths, frozen basis). / 양 채널 실제 경로."""
    chain = small_chain(monkeypatch)
    history = generate_predictive_history(
        {"U235": 8., "Co59": 2.}, sp.csr_matrix([[-.3, 0], [0, -.2]]),
        {ROOTS[0]: [2., 1.], ROOTS[1]: [.5, 4.]}, [0., .3, 1.],
        ROOTS, {ROOTS[0]: 16., ROOTS[1]: 1.}, records())
    table = prepare_unified_tallies(roots=ROOTS, history=history,
                                   cooling_times=[1., 2.], energy_grid_eV=[1.],
                                   chain_file=chain, broadcast=False)
    # Independent event-balance matrix, built without production assembly.
    a = np.zeros((6, 6))
    a[2, 2], a[3, 3], a[4, 4] = -1, -2, -3
    a[3, 2], a[4, 2], a[4, 3], a[5, 4] = .4, .6, 2, 3
    seeds = ([0, 0, 1.2, .8, 0, 0], [0, 0, .25, .75, 0, 0])
    for root, seed in zip(ROOTS, seeds):
        state = np.r_[np.zeros(6), 1.]
        for dt, shape in zip(np.diff(history.edges_s), history.shapes(ROOTS)[root]):
            aug = np.zeros((7, 7))
            aug[:6, :6], aug[:6, 6] = a, np.array(seed)*shape
            state = scipy.linalg.expm(aug*dt) @ state
        alpha = 922350 if root[0] == "U235" else 270590
        for row, emitter, lam in [(2, 270600, 1), (3, 280600, 2), (4, 290600, 3)]:
            for line, intensity in enumerate([1., .5]):
                key = (alpha, root[1], emitter, line, 0)
                expected = np.array([(scipy.linalg.expm(a*t) @ state[:6])[row]*lam*intensity for t in [1., 2.]])
                np.testing.assert_allclose(table.factors[key]*table.a_bar[key], expected, rtol=RTOL, atol=ATOL)
    factors = evaluate_correction_factors(table, [0.])
    assert factors.basis_id == table.basis_id
    assert any(v[0] > 1 for v in factors.values())
    assert all(len(k) == 5 for k in factors) and all(len(g) == 3 for g in table.A_bar)
    table.a_bar[next(iter(table.a_bar))] *= 2
    with pytest.raises(ValueError, match="Stale"):
        evaluate_correction_factors(table, [0.])


@pytest.mark.parametrize("beta", [0., .4, 1.])
def test_fold_preserved_and_true_emission_lambda(monkeypatch, beta):
    """Self-target fold retained, emission uses true lambda. / 접힘 보존."""
    chain = small_chain(monkeypatch)
    chain.nuclides[2].decay_modes = [DecayTuple("fission", "Co60", beta)]
    matrix, _, _ = _build_decay_matrix(chain)
    assert matrix[2, 2] == pytest.approx(-1+beta, abs=ATOL)
    h = HistoryInput("constant_regression", "material:test", [0., 1.],
                     {ROOTS[1]: [1.]}, {ROOTS[1]: 1.}, {"fixture": __file__})
    table = prepare_unified_tallies(roots=[ROOTS[1]], history=h,
                                   cooling_times=[0.], chain_file=chain, broadcast=False)
    expected = .25 if beta == 1 else .25*(-math.expm1(-(1-beta)))/(1-beta)
    assert table.a_bar[(270590, 102, 270600, 0, 0)] == pytest.approx(expected, rel=RTOL, abs=ATOL)


def test_missing_and_invalid_inputs_reach_producer(monkeypatch):
    """Readiness and invalid-data branches cannot return a table. / 미준비 차단."""
    chain = small_chain(monkeypatch)
    h = generate_predictive_history(None, None, None, [0., 1.], ROOTS, {}, {})
    assert h.status == "NEEDS_SOURCE"
    with pytest.raises(HistoryNotReadyError, match="NOT_READY"):
        prepare_unified_tallies(roots=ROOTS, history=h, cooling_times=[0.], chain_file=chain, broadcast=False)
    h = HistoryInput("reference_supplied", "material:test", [0., 1.],
                     {ROOTS[1]: [1.]}, {}, {"reference": __file__})
    with pytest.raises(HistoryNotReadyError):
        prepare_unified_tallies(roots=[ROOTS[1]], history=h, cooling_times=[0.], chain_file=chain, broadcast=False)
    h.reference_rates_per_s = {ROOTS[1]: 1.}
    table = prepare_unified_tallies(roots=[ROOTS[1]], history=h, cooling_times=[0.], chain_file=chain, broadcast=False)
    assert table.history.mode == "reference_supplied"
    h.rates_per_s = {ROOTS[1]: [float("nan")]}
    with pytest.raises(ValueError):
        prepare_unified_tallies(roots=[ROOTS[1]], history=h, cooling_times=[0.], chain_file=chain, broadcast=False)
    h.rates_per_s, h.event_representation = {ROOTS[1]: [1.]}, "endogenous"
    with pytest.raises(ValueError, match="disjoint exogenous events"):
        prepare_unified_tallies(roots=[ROOTS[1]], history=h, cooling_times=[0.], chain_file=chain, broadcast=False)


def test_zero_irradiation_and_signed_diagnostic_seed(monkeypatch):
    """Zero irradiation and signed lower-kernel seeds. / 영 조사 및 부호 보존."""
    chain = small_chain(monkeypatch)
    h = HistoryInput("constant_regression", "material:test", [0.],
                     {ROOTS[1]: []}, {ROOTS[1]: 1.}, {"fixture": __file__})
    table = prepare_unified_tallies(roots=[ROOTS[1]], history=h, cooling_times=[0.], chain_file=chain, broadcast=False)
    assert not table.factors and table.A_bar[(270590, 102, 0)] == 0
    result = normalized_inventory_segment(sp.csr_matrix([[-1.]]), np.array([-2.]), 1, 1, np.zeros(1))
    np.testing.assert_allclose(result, [-2*(1-math.exp(-1))], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("lam", [1e-8, 1., 1e4])
def test_flat_multisegment_equal_decay_constants(lam):
    """Irradiation-solver flat regression across equal/long/short lifetimes. / 상수 회귀."""
    a = np.array([[-lam, 0.], [lam, -lam]])
    seed = np.array([1., 0.])
    result = np.zeros(2)
    for dt in [.3, .7]:
        result = normalized_inventory_segment(sp.csr_matrix(a), seed, 1., dt, result)
    aug = np.zeros((3, 3))
    aug[:2, :2], aug[:2, 2] = a, seed
    expected = (scipy.linalg.expm(aug) @ [0., 0., 1.])[:2]
    np.testing.assert_allclose(result, expected, rtol=RTOL, atol=ATOL)


def test_activation_seed_scale_and_same_parent_reaction_identity(monkeypatch):
    """Activation seed sum need not be one; two reactions cannot alias. / 분기량 보존."""
    chain = small_chain(monkeypatch)
    root1, root2 = ROOTS[1], ("Co59", 103, 0)
    chain.nuclides[1].reactions = [ReactionTuple("(n,gamma)", "Co60", 0, 2.),
                                  ReactionTuple("(n,p)", "Co60", 0, .5)]
    h = HistoryInput("constant_regression", "material:test", [0., .3, 1.],
                     {root1: [1., 1.], root2: [1., 1.]}, {root1: 1., root2: 1.}, {"fixture": __file__})
    table = prepare_unified_tallies(roots=[root1, root2], history=h, cooling_times=[0.], chain_file=chain, broadcast=False)
    key1, key2 = (270590, 102, 270600, 0, 0), (270590, 103, 270600, 0, 0)
    assert table.a_bar[key1] == pytest.approx(2*(1-math.exp(-1)), rel=RTOL, abs=ATOL)
    assert table.a_bar[key2] == pytest.approx(.5*(1-math.exp(-1)), rel=RTOL, abs=ATOL)
    assert (270590, 102, 0) in table.A_bar and (270590, 103, 0) in table.A_bar


def test_ten_equal_line_cdf_endpoint_frozen_at_one(monkeypatch):
    """Complete supported CDF ends at one before hashing. / 동결 전 끝점."""
    from openmc.deplete.d1s_method_f_precompute import _basis_digest
    chain = small_chain(monkeypatch)
    chain.nuclides[1].reactions = [ReactionTuple("(n,gamma)", "Co60", 0, 1.)]
    for nuc in chain.nuclides:
        nuc.sources.clear()
    emitter = chain.nuclides[2]
    emitter.sources["photon"] = openmc.stats.Discrete(
        np.arange(1, 11)*1e5, np.ones(10))
    h = HistoryInput("constant_regression", "material:test", [0., 1.],
                     {ROOTS[1]: [1.]}, {ROOTS[1]: 1.}, {"fixture": __file__})
    table = prepare_unified_tallies(roots=[ROOTS[1]], history=h, cooling_times=[0.],
                                   chain_file=chain, broadcast=False)
    group = (270590, 102, 0)
    weights = [table.a_bar[(group[0], group[1], k, line, group[2])]
               for k, line in table.support_index[group]]
    assert len(weights) == 10 and len(set(weights)) == 1
    # This fixture exercises the former failure rather than an exact endpoint.
    raw_endpoint = np.cumsum(np.asarray(weights)/table.A_bar[group])[-1]
    assert raw_endpoint != 1.0
    cdf = table.sampling_cdf[group]
    assert cdf[-1] == 1.0 and np.all(np.diff(np.r_[0., cdf]) > 0)
    assert np.all(np.isfinite(cdf)) and np.all(cdf <= 1.0)
    assert _basis_digest(table) == table.basis_id
    before = cdf.copy()
    factors = evaluate_correction_factors(table, [.5])
    assert factors.basis_id == table.basis_id
    np.testing.assert_array_equal(table.sampling_cdf[group], before)
    table.sampling_cdf[group][-1] = raw_endpoint
    with pytest.raises(ValueError, match="Stale"):
        evaluate_correction_factors(table, [.5])


@pytest.mark.parametrize("case", ["zero_time", "zero_rates", "cutoff", "missing_photons", "partial_zero"])
def test_source_zero_evidence_is_derived_and_basis_bound(monkeypatch, case):
    """Zero-source evidence differs from omitted support. / 구조적 영."""
    from openmc.deplete.d1s_method_f_precompute import _basis_digest
    chain = small_chain(monkeypatch)
    roots = (ROOTS[1], ("Co59", 103, 0))
    chain.nuclides[1].reactions.append(ReactionTuple("(n,p)", "Co60", 0, 1.))
    edges = [0.] if case == "zero_time" else [0., 1.]
    rates = {root: ([] if case == "zero_time" else [0.] if case == "zero_rates" else [1.])
             for root in roots}
    if case == "partial_zero":
        rates[roots[0]] = [0.]
    if case == "missing_photons":
        for nuc in chain.nuclides:
            nuc.sources.clear()
    h = HistoryInput("constant_regression", "material:test", edges,
                     rates, {root: 1. for root in roots},
                     {"fixture": __file__, "all_roots_zero": True})
    # The production default support policy keeps a line when its envelope exceeds
    # relative_cutoff times the envelope sum of its root. The cutoff case plants a complete
    # omission with relative_cutoff 1.0: no line exceeds the whole sum.
    support = {"relative_cutoff": 1.} if case == "cutoff" else {}
    table = prepare_unified_tallies(roots=roots, history=h, cooling_times=[0.],
                                   chain_file=chain, broadcast=False, **support)
    assert table.provenance.support_policy == "relative_complete_positive_v1"
    evidence = table._kernel_state["source_zero_evidence"]
    assert evidence["zero_initial_kernel_state"] is True
    assert evidence["all_roots_zero"] == (case in {"zero_time", "zero_rates"})
    assert evidence["zero_irradiation"] == (case == "zero_time")
    if case != "partial_zero":
        assert not table.factors
    if case == "cutoff":
        assert all(table.diagnostics.f_omit_source[root] == 1. for root in roots)
    if case == "missing_photons":
        assert "Co60" in table.diagnostics.missing_decay_photon_data
    if case == "partial_zero":
        assert evidence["per_root"][(270590, 102, 0)] == "zero_root_history"
        assert evidence["per_root"][(270590, 103, 0)] is None
    assert _basis_digest(table) == table.basis_id
    evidence["all_roots_zero"] = not evidence["all_roots_zero"]
    with pytest.raises(ValueError, match="Stale"):
        evaluate_correction_factors(table, [.5])
