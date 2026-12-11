"""Basis, uncertainty and predicate tests; 통합 인터페이스 단위 시험.

Developer: Sunghwan Yun
Institution: KAERI

Frozen before execution: RTOL=1e-12, ATOL=1e-14, deterministic N=4.
These are numerical comparison tolerances, not physics acceptance criteria.
"""
from types import SimpleNamespace
import ast
import ctypes
from pathlib import Path
import sys

import h5py
import lxml.etree as ET
import numpy as np
import pytest
import openmc
from openmc.deplete import d1s
from openmc.deplete.d1s_method_f_audit import audit_unified_reduction

RTOL, ATOL, N = 1e-12, 1e-14, 4
BASIS = 'a' * 64
KEYS = ((270590, 102, 270600, 0, 0), (922350, 18, 541350, 0, 1))


class Factors(dict):
    basis_id = BASIS
    ordered_keys = KEYS


@pytest.fixture
def table():
    """Independent two-channel wire fixture; 양 채널 직렬화 시험표."""
    return SimpleNamespace(
        schema_version=1, key_arity=5, group_arity=3, basis_id=BASIS,
        factors=Factors({KEYS[0]: np.array([.5, -2.]), KEYS[1]: np.array([2., .25])}),
        a_bar={KEYS[0]: 3., KEYS[1]: 5.},
        A_bar={(270590, 102, 0): 3., (922350, 18, 1): 5.},
        sampling_cdf={(270590, 102, 0): np.array([1.]), (922350, 18, 1): np.array([1.])},
        support_index={(270590, 102, 0): [(270600, 0)], (922350, 18, 1): [(541350, 0)]},
        lines={'Co60': [(1e6, 1.)], 'Xe135': [(2e6, .5)]},
        energy_grid_eV=np.array([.0253, 1e6]), cooling_times_s=np.array([0., 10.]),
        history=SimpleNamespace(status='READY', scope_id='fixture', mode='constant_regression',
            reference_rates_per_s={('Co59', 102, 0): 14., ('U235', 18, 1): 21.}))


def test_filter_xml_hdf5_legacy(tmp_path):
    f = openmc.FissionParentFilter(KEYS)
    assert (f.schema_version, f.key_arity, f.num_bins) == (1, 5, 2)
    assert openmc.FissionParentFilter.from_xml_element(f.to_xml_element()) == f
    with h5py.File(tmp_path/'filter.h5', 'w') as h5:
        group = h5.create_group('filter 19')
        group['type'] = np.bytes_('fissionparent')
        group['schema_version'], group['key_arity'] = 1, 5
        group['bins'], group['n_bins'] = np.asarray(KEYS).reshape(-1), 2
        assert openmc.FissionParentFilter.from_hdf5(group) == f
    legacy = openmc.FissionParentFilter([(922350, 541350, 0, 1)])
    restored = openmc.FissionParentFilter.from_xml_element(legacy.to_xml_element())
    assert (restored.schema_version, restored.key_arity) == (0, 4)
    assert restored != f
    assert f.get_bin_index(KEYS[1]) == 1
    frame = f.get_pandas_dataframe(4, 2)
    assert len(frame) == 4
    assert frame[('fissionparent', 'reaction_mt')].tolist() == [102, 102, 18, 18]


@pytest.mark.parametrize('version,arity', [(1, 4), (0, 5), (2, 5), (None, 5)])
def test_wire_version_mismatch(version, arity):
    elem = ET.Element('filter', id='1', type='fissionparent')
    if version is not None:
        ET.SubElement(elem, 'schema_version').text = str(version)
    ET.SubElement(elem, 'key_arity').text = str(arity)
    ET.SubElement(elem, 'bins').text = ' '.join(map(str, KEYS[0]))
    with pytest.raises(ValueError):
        openmc.FissionParentFilter.from_xml_element(elem)


@pytest.mark.parametrize('key', [(270590, 102, 270600, 0, 1),
    (270590, 0, 270600, 0, 0), (270590, 102, 270600, -1, 0),
    (-1, -1, -1, -1, -1), (2**40, 18, 541350, 0, 0), (270590, 102.5, 270600, 0, 0)])
def test_bad_full_key(key):
    with pytest.raises((ValueError, TypeError)):
        openmc.FissionParentFilter([key], schema_version=1)


def test_real_buffers_and_tally_factory(table, monkeypatch):
    captured = []
    class Function:
        def __call__(self, *args):
            n, nc, ng = args[0].value, args[3].value, args[4].value
            captured.append((np.ctypeslib.as_array(args[1], shape=(5*n,)).copy(),
                             np.ctypeslib.as_array(args[2], shape=(n*nc,)).copy(),
                             np.ctypeslib.as_array(args[5], shape=(3*ng,)).copy()))
            return 0
    fn = Function()
    lib = SimpleNamespace(_dll=SimpleNamespace(openmc_unified_set_precompute_v1=fn))
    monkeypatch.setitem(sys.modules, 'openmc.lib', lib)
    monkeypatch.setattr(openmc, 'lib', lib, raising=False)
    d1s.install_method_f_precompute_table(table)
    np.testing.assert_array_equal(captured[0][0], np.asarray(KEYS).reshape(-1))
    np.testing.assert_array_equal(captured[0][1], [.5, -2., 2., .25])
    np.testing.assert_array_equal(captured[0][2], [270590, 102, 0, 922350, 18, 1])
    tally, _ = d1s.prepare_fission_dose_tallies(table)
    assert tuple(map(tuple, tally.filters[-1].bins)) == KEYS
    assert tally.filters[-1].basis_id == BASIS
    assert len(fn.argtypes) == 16


def test_missing_v1_no_fallback(table, monkeypatch):
    lib = SimpleNamespace(_dll=SimpleNamespace(openmc_method_f_set_precompute=lambda: 0))
    monkeypatch.setitem(sys.modules, 'openmc.lib', lib)
    monkeypatch.setattr(openmc, 'lib', lib, raising=False)
    with pytest.raises(RuntimeError, match='versioned unified runtime'):
        d1s.install_method_f_precompute_table(table)


@pytest.mark.parametrize('defect', ['schema', 'stride', 'missing_cdf', 'cdf', 'line', 'factor', 'basis', 'history'])
def test_bad_install_before_runtime(table, defect):
    if defect == 'schema': table.schema_version = 2
    if defect == 'stride': table.group_arity = 2
    if defect == 'missing_cdf': table.sampling_cdf.pop((270590, 102, 0))
    if defect == 'cdf': table.sampling_cdf[(270590, 102, 0)] = np.array([.4])
    if defect == 'line': table.lines.pop('Co60')
    if defect == 'factor': table.factors[KEYS[0]] = np.array([np.nan, 0])
    if defect == 'basis': table.basis_id = 'b'*64
    if defect == 'history': table.history.status = 'NEEDS_SOURCE'
    with pytest.raises(ValueError): d1s.install_method_f_precompute_table(table)


def test_frozen_factors_and_signed_scaling(table):
    snapshot = d1s.freeze_unified_factors(table, 1)
    raw = np.array([[1., 2.], [2., 4.], [3., 6.], [4., 8.]])
    original = raw.copy()
    scores = d1s.UnifiedBatchScores(KEYS, BASIS, raw)
    first = d1s.reduce_unified_batch_scores(scores, snapshot, 7.)
    table.factors[KEYS[0]][1] = 99.
    second = d1s.reduce_unified_batch_scores(scores, snapshot, 7.)
    expected = np.array([-10.5, -21., -31.5, -42.])
    np.testing.assert_allclose(first.total_realizations, expected, rtol=RTOL, atol=ATOL)
    assert first.mean == second.mean == expected.mean()
    assert first.std_dev == pytest.approx(np.std(expected, ddof=1)/2, rel=RTOL, abs=ATOL)
    np.testing.assert_array_equal(raw, original)
    assert np.all(first.per_bin_std_dev >= 0)
    assert first.status == 'COMPUTED'


@pytest.mark.parametrize('sign', [1., -1.])
def test_total_covariance(sign):
    raw = np.array([[1., sign], [2., 2*sign], [3., 3*sign], [4., 4*sign]])
    f = d1s.FrozenUnifiedFactors(KEYS, BASIS, (1., 1.))
    result = d1s.reduce_unified_batch_scores(d1s.UnifiedBatchScores(KEYS, BASIS, raw), f, 7.)
    assert result.std_dev == pytest.approx(np.std(raw.sum(axis=1)*7, ddof=1)/2, abs=ATOL, rel=RTOL)
    assert result.std_dev != pytest.approx(np.linalg.norm(result.per_bin_std_dev), abs=ATOL)


def test_missing_data_and_interval():
    f = d1s.FrozenUnifiedFactors(KEYS, BASIS, (-2., .5))
    scores = d1s.UnifiedBatchScores(KEYS, BASIS, None, [3., 4.], [1., 2.])
    result = d1s.reduce_unified_batch_scores(scores, f, 7.)
    assert result.mean == -28.
    assert result.std_dev is None and result.std_dev_interval == (7., 21.)
    assert result.status == 'NEEDS_REALIZATIONS'
    missing = d1s.reduce_unified_batch_scores(d1s.UnifiedBatchScores(KEYS, BASIS), f, 7.)
    assert missing.status == 'NEEDS_SOURCE' and missing.mean is None
    single = d1s.reduce_unified_batch_scores(d1s.UnifiedBatchScores(KEYS, BASIS, [[1., 2.]]), f, 7.)
    assert single.status == 'NEEDS_REALIZATIONS' and single.std_dev is None


def test_basis_and_order():
    f = d1s.FrozenUnifiedFactors(KEYS, BASIS, (1., 1.))
    for keys, basis in [(KEYS[::-1], BASIS), (KEYS, 'b'*64)]:
        with pytest.raises(ValueError, match='Ordered keys/basis_id'):
            d1s.reduce_unified_batch_scores(d1s.UnifiedBatchScores(keys, basis, [[1., 2.]]), f, 1.)


def test_source_normalization(table):
    roots = {('Co59', 102, 0): 2., ('U235', 18, 1): 3.}
    norm = d1s.freeze_unified_source_normalization(table, 35., 5., roots,
        source_records=({'path': 'analytic-fixture'},), rtol=RTOL, atol=ATOL)
    assert norm.source_scale == 7. and norm.denominator_per_source == 5.
    roots[('Co59', 102, 0)] = 9.
    assert norm.roots[0][2] == 2.
    with pytest.raises(ValueError, match='restored rate mismatch'):
        d1s.freeze_unified_source_normalization(table, 35., 5., roots,
            source_records=({'path': 'analytic-fixture'},), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('computed,support,count,status,defect', [
    (False, True, 0, 'NC', None), (True, False, 0, 'C0', None),
    (True, True, 0, 'U0', None), (True, True, 4, 'V', None),
    (True, False, 4, None, 'STRUCTURAL_INCONSISTENCY')])
def test_actual_audit_route(computed, support, count, status, defect):
    f = d1s.FrozenUnifiedFactors(KEYS, BASIS, (1., 1.))
    raw = np.ones((N, 2)) if count else np.zeros((N, 2))
    scores = d1s.UnifiedBatchScores(KEYS, BASIS, raw if computed else None)
    report = audit_unified_reduction(scores, f, 7., structural_support=dict.fromkeys(KEYS, support),
                                    reference_means=dict.fromkeys(KEYS, 0.), representable=False)
    for cell in report['cells']:
        assert cell['status'] == status and cell['defect'] == defect
        assert cell['comparison_status'] == 'R0'
        assert cell['representation_status'] == 'NA'
        if not computed: assert cell['mean'] is None


def test_audit_reference_present_and_missing():
    f = d1s.FrozenUnifiedFactors(KEYS, BASIS, (1., 1.))
    raw = np.ones((N, 2))
    scores = d1s.UnifiedBatchScores(KEYS, BASIS, raw)
    report = audit_unified_reduction(scores, f, 7., structural_support=dict.fromkeys(KEYS, True),
                                    reference_means={KEYS[0]: 2.})
    assert report['cells'][0]['comparison_status'] == 'DEFINED'
    assert report['cells'][0]['relative_difference'] == 2.5
    assert report['cells'][1]['comparison_status'] == 'NEEDS_SOURCE'
    assert report['cells'][0]['representation_status'] == 'REPRESENTABLE'


def test_summary_audit_keeps_computed_values_with_missing_counts():
    f = d1s.FrozenUnifiedFactors(KEYS, BASIS, (1., 1.))
    scores = d1s.UnifiedBatchScores(KEYS, BASIS, None, [1., 2.], [.1, .2])
    report = audit_unified_reduction(scores, f, 7., structural_support=dict.fromkeys(KEYS, True))
    assert report['status'] == 'NEEDS_REALIZATIONS'
    assert report['cells'][0]['mean'] == 7.
    assert report['cells'][0]['E'] is True
    assert report['cells'][0]['n'] is None
    assert report['cells'][0]['status'] is None
    assert report['cells'][0]['defect'] == 'MISSING_REALIZATION_COUNTS'


def test_actual_tally_correction_scales_signed_mean_absolute_error(table):
    tally, _ = d1s.prepare_fission_dose_tallies(table)
    tally._sp_filename = 'analytic-fixture.h5'
    tally._results_read = True
    tally.nuclides = ['total']
    tally._mean = np.array([[[2.]], [[4.]]])
    tally._std_dev = np.array([[[.2]], [[.4]]])
    tally._sum = tally._mean * 4
    tally._sum_sq = np.array([[[17.]], [[68.]]])
    old_mean, old_std = tally.mean.copy(), tally.std_dev.copy()
    corrected = d1s.apply_fission_yield_correction(tally, table.factors, 1)
    np.testing.assert_allclose(corrected.mean.ravel(), [-4., 1.], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(corrected.std_dev.ravel(), [.4, .1], rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(tally.mean, old_mean)
    np.testing.assert_array_equal(tally.std_dev, old_std)


def _load_layout_producer():
    """Load the exact source producer without loading a transport DLL; 배치 함수 직접 검사."""
    path = Path(d1s.__file__).parents[1]/'lib'/'core.py'
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == '_source_site_layout')
    ns = {name: getattr(ctypes, name) for name in
          ('POINTER', 'c_int', 'c_double', 'c_int64', 'byref')}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ns)
    return ns['_source_site_layout']


@pytest.mark.parametrize('method_d,method_f,size', [(0, 0, 104), (1, 0, 112), (0, 1, 128), (1, 1, 128)])
def test_sourcesite_four_layouts(method_d, method_f, size):
    class Query:
        def __call__(self, dp, fp, sp):
            dp._obj.value, fp._obj.value, sp._obj.value = method_d, method_f, size
            return 0
    fields, expected = _load_layout_producer()(SimpleNamespace(openmc_d1sf_source_site_layout_v1=Query()))
    struct = type('Site', (ctypes.Structure,), {'_fields_': fields})
    assert ctypes.sizeof(struct) == expected == size
    assert ('chain_step' in dict(fields)) == bool(method_d)
    assert ('reaction_mt' in dict(fields)) == bool(method_f)
    if method_f:
        assert struct.reaction_mt.offset == (96 if method_d else 92)
        assert struct.parent_id.offset == 112


def test_sourcesite_stale_and_missing():
    producer = _load_layout_producer()
    fields, size = producer(SimpleNamespace())
    assert size is None and 'reaction_mt' not in dict(fields)
    with pytest.raises(RuntimeError, match='Stale Method F'):
        producer(SimpleNamespace(openmc_method_f_set_precompute=True))
    class Query:
        def __call__(self, *args): return 1
    with pytest.raises(RuntimeError, match='query failed'):
        producer(SimpleNamespace(openmc_d1sf_source_site_layout_v1=Query()))


def test_actual_kernel_table_install_contract(monkeypatch):
    """Exercise the real precompute-to-reduction basis boundary; 실제 생성 테이블의 경계 검사."""
    from tests.unit_tests.test_d1sf_unified_kernel import small_chain, records
    from openmc.deplete.d1s_unified_history import HistoryInput
    chain = small_chain(monkeypatch)
    root = ('Co59', 102, 0)
    history = HistoryInput(mode='constant_regression', scope_id='material:test',
        edges_s=[0., 1.], rates_per_s={root: [2.]}, reference_rates_per_s={root: 2.},
        source_records=records())
    table = d1s.prepare_unified_tallies(roots=[root], history=history,
        cooling_times=[0., 1.], chain_file=chain, broadcast=False)
    payload = d1s._marshal_unified_precompute(table)
    assert payload['n_grid'] == 0  # Activation extent-one index is not an energy grid.
    assert payload['n_a_bar'] == 1
    frozen = d1s.freeze_unified_factors(table, 0)
    assert frozen.basis_id == table.basis_id
    table.a_bar[next(iter(table.a_bar))] *= 2
    with pytest.raises(ValueError, match='Stale or modified'):
        d1s.freeze_unified_factors(table, 0)


# Repair fixtures, frozen before execution. Endpoint checks are exact;
# reference 1e-20 and atol 1e-14 intentionally plant a permissive closeness test.
@pytest.mark.parametrize('numerator,root_rate,rtol,atol', [
    (1., 0., RTOL, 1e-14), (1., 0., 1e20, 0.),
    (0., 1., RTOL, 1e-14), (0., 1., 1e20, 0.)])
def test_repair_zero_restored_rate_rejected_before_tolerance(table, numerator, root_rate, rtol, atol):
    refs = table.history.reference_rates_per_s
    refs[('Co59', 102, 0)] = 1e-20
    rates = {('Co59', 102, 0): root_rate, ('U235', 18, 1): 21.}
    with pytest.raises(ValueError, match='zero restored transport rate'):
        d1s.freeze_unified_source_normalization(table, numerator, 1., rates,
            source_records=({'path': 'zero-root-plant'},), rtol=rtol, atol=atol)


def test_repair_filter_duplicates_keep_last_bin():
    key = (922350, 541350, 0, 1)
    legacy = openmc.FissionParentFilter([key, key])
    assert legacy.schema_version == 0 and legacy.num_bins == 2
    assert legacy.get_bin_index(key) == 1
    assert openmc.FissionParentFilter.from_xml_element(legacy.to_xml_element()) == legacy
    unified = openmc.FissionParentFilter([KEYS[0], KEYS[0]], schema_version=1)
    assert unified.num_bins == 2 and unified.get_bin_index(KEYS[0]) == 1
    with pytest.raises(ValueError, match='unique full keys'):
        d1s.FrozenUnifiedFactors((KEYS[0], KEYS[0]), BASIS, (1., 1.))


@pytest.mark.parametrize('endpoint', [np.nextafter(1., 0.), np.nextafter(1., 2.)])
def test_repair_near_one_cdf_rejected_before_abi(table, monkeypatch, endpoint):
    called = []
    class Function:
        def __call__(self, *args):
            called.append(True)
            return 0
    lib = SimpleNamespace(_dll=SimpleNamespace(openmc_unified_set_precompute_v1=Function()))
    monkeypatch.setitem(sys.modules, 'openmc.lib', lib)
    monkeypatch.setattr(openmc, 'lib', lib, raising=False)
    table.sampling_cdf[(270590, 102, 0)][-1] = endpoint
    before = table.sampling_cdf[(270590, 102, 0)].copy()
    with pytest.raises(ValueError, match='CDF must increase to one'):
        d1s.install_method_f_precompute_table(table)
    assert called == []
    np.testing.assert_array_equal(table.sampling_cdf[(270590, 102, 0)], before)


@pytest.mark.parametrize('case,expected', [
    ('zero_time', 'COMPUTED_SOURCE_ZERO'), ('zero_rate', 'COMPUTED_SOURCE_ZERO'),
    ('cutoff', 'NEEDS_SOURCE'), ('missing_lines', 'NEEDS_SOURCE'), ('positive', 'READY')])
def test_repair_real_producer_support_readiness(monkeypatch, case, expected):
    from tests.unit_tests.test_d1sf_unified_kernel import small_chain, records
    from openmc.deplete.d1s_unified_history import HistoryInput
    chain = small_chain(monkeypatch)
    if case == 'missing_lines':
        for nuclide in chain.nuclides:
            nuclide.sources.clear()
    root = ('Co59', 102, 0)
    edges = [0.] if case == 'zero_time' else [0., 1.]
    rates = [] if case == 'zero_time' else [0. if case == 'zero_rate' else 2.]
    history = HistoryInput(mode='constant_regression', scope_id='material:test',
        edges_s=edges, rates_per_s={root: rates}, reference_rates_per_s={root: 2.},
        source_records=records())
    # The production default support policy keeps a line when its envelope exceeds
    # relative_cutoff times the envelope sum of its root. The cutoff case plants a complete
    # omission with relative_cutoff 1.0: no line exceeds the whole sum.
    support = {'relative_cutoff': 1.0} if case == 'cutoff' else {}
    table = d1s.prepare_unified_tallies(roots=[root], history=history,
        cooling_times=[0.], chain_file=chain, broadcast=False, **support)
    assert table.provenance.support_policy == 'relative_complete_positive_v1'
    readiness = d1s.unified_source_readiness(table)
    assert readiness['status'] == expected
    assert readiness['basis_id'] == table.basis_id
    if expected != 'READY':
        with pytest.raises(ValueError, match=expected):
            d1s.prepare_fission_dose_tallies(table)
    else:
        tally, _ = d1s.prepare_fission_dose_tallies(table)
        assert tally.filters[-1].num_bins > 0
