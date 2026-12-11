"""Frozen-basis and CDF-diagnostic repair controls; actual candidate functions are executed.

Developer: Sunghwan Yun
Institution: KAERI
"""
from copy import deepcopy
from fractions import Fraction
import math
import numpy as np
import pytest
import openmc
from openmc.deplete import Chain, Nuclide
from openmc.deplete.nuclide import ReactionTuple, FissionYieldDistribution
from openmc.deplete._d1s_numeric import exact_cdf
from openmc.deplete.d1s_method_f_precompute import (
    prepare_unified_tallies, prepare_fission_tallies, _validate_response_null_table)
from openmc.deplete.d1s_unified_history import HistoryInput
from openmc.deplete.d1s import (
    _marshal_unified_precompute, imcn_precompute_method_d, _MethodDChainSpec)
from test_d1sf_authorized_cl_and_floor import mixed_fixture


def test_constructor_revalidation_and_marshal_keep_unknown(tmp_path):
    roots, history, chain = mixed_fixture(tmp_path)
    table = prepare_unified_tallies(roots=roots, history=history,
        chain_file=chain, cooling_times=[0., 1.], broadcast=False)
    state = table._kernel_state
    assert state['response_null_evidence'] == history.response_null_roots
    assert state['response_null_evidence'] is not history.response_null_roots
    assert state['response_null_chain_sha256'] == history.response_null_roots[roots[1]]['kernel']['chain_sha256']
    assert np.asarray(state['response_null_lambdas']).shape == (5,)
    basis = table.basis_id
    before = {k: np.asarray(v).tobytes() for k,v in table.factors.items()}
    assert _validate_response_null_table(table) == history.response_null_roots
    assert _marshal_unified_precompute(table)
    assert basis == table.basis_id
    assert before == {k: np.asarray(v).tobytes() for k,v in table.factors.items()}
    assert history.rates_per_s[roots[1]] is None
    assert history.reference_rates_per_s[roots[1]] is None
    assert state['terminal'][(170370,17,0)] is None


@pytest.mark.parametrize('change', ['missing_evidence','missing_lambdas','missing_chain',
    'malformed_evidence','malformed_lambdas','malformed_chain','hash_mismatch'])
def test_corrupt_frozen_fields_reject_without_basis_rewrite(tmp_path, change):
    roots, history, chain = mixed_fixture(tmp_path)
    table = prepare_unified_tallies(roots=roots, history=history,
        chain_file=chain, cooling_times=[0.,1.], broadcast=False)
    state = table._kernel_state
    fields = {'evidence':'response_null_evidence','lambdas':'response_null_lambdas',
              'chain':'response_null_chain_sha256'}
    if change.startswith('missing_'):
        state.pop(fields[change[len('missing_'):]])
    elif change == 'malformed_evidence':
        state['response_null_evidence'] = []
    elif change == 'malformed_lambdas':
        state['response_null_lambdas'] = None
    elif change == 'malformed_chain':
        state['response_null_chain_sha256'] = 'invalid'
    else:
        state['response_null_chain_sha256'] = 'f'*64
    with pytest.raises(ValueError, match='Response-null'):
        _validate_response_null_table(table)
    with pytest.raises(ValueError):
        _marshal_unified_precompute(table)
    assert state['terminal'][(170370,17,0)] is None


def assert_diagnostic(error, expected_key):
    row = error.cdf_diagnostic
    assert row['index'] == 1 and row['ordered_key'] == expected_key
    weight = float.fromhex(row['weight_hex'])
    assert math.isfinite(weight) and weight > 0.
    assert Fraction.from_float(weight) == Fraction(int(row['weight_numerator']), int(row['weight_denominator']))
    assert row['previous_prefix_hex'] == row['current_prefix_hex'] == 1.0.hex()
    assert row['status'] == 'COLLAPSED_OR_NONMONOTONE_PREFIX'
    assert repr(expected_key) in str(error) and row['weight_hex'] in str(error)


def test_direct_exact_diagnostic_and_key_count():
    weights = [1., 2.**-60]
    before = np.array(weights).tobytes()
    with pytest.raises(ValueError, match='UNREPRESENTABLE_POSITIVE_CDF_INCREMENT') as caught:
        exact_cdf(weights, ordered_keys=['head','tiny'])
    assert_diagnostic(caught.value, 'tiny')
    assert caught.value.cdf_diagnostic['weight_hex'] == weights[1].hex()
    assert np.array(weights).tobytes() == before
    with pytest.raises(ValueError, match='ordered-key count'):
        exact_cdf(weights, ordered_keys=['head'])


@pytest.mark.parametrize('caller', ['unified','legacy','method_d'])
def test_all_actual_callers_retain_ordered_failure_identity(tmp_path, monkeypatch, caller):
    tiny = 2.**-60
    if caller == 'unified':
        roots, _, chain_path = mixed_fixture(tmp_path)
        chain = Chain.from_xml(chain_path)
        next(n for n in chain.nuclides if n.name=='Co60').sources['photon'] = openmc.stats.Discrete([1e5,2e5],[1.,tiny])
        root = roots[0]
        # Source records present: HistoryInput.shapes refuses an empty mapping before the CDF is built.
        history = HistoryInput('reference_supplied','unit:positive',[0.,1.],
            {root:[1.]},{root:1.},{'fixture':__file__},status='READY')
        def produce():
            return prepare_unified_tallies(roots=[root], history=history,
                chain_file=chain, cooling_times=[0.,1.], broadcast=False,
                support_policy='absolute_legacy_v1',a_min=0.)
        key = (270590,102,270600,1,0)
    elif caller == 'legacy':
        chain=Chain(); parent=Nuclide('U235'); emitter=Nuclide('Co60')
        parent.reactions=[ReactionTuple('fission',None,0.,1.)]
        parent.yield_data=FissionYieldDistribution({1.:{'Co60':1.}})
        emitter.half_life=math.log(2.);chain.nuclides=[parent,emitter]
        monkeypatch.setattr(openmc.data,'decay_photon_energy',lambda name:
            openmc.stats.Discrete([1e5,2e5],[1.,tiny]) if name=='Co60' else None)
        def produce():
            return prepare_fission_tallies(t_irr=1., cooling_times=[0.],
                parents=['U235'],energy_grid_eV=[1.],chain_file=chain,
                support_policy='absolute_legacy_v1',a_min=0.,broadcast=False)
        key=(922350,270600,1,0)
    else:
        spec=_MethodDChainSpec('Co60',1,[1.],[[(1e5,1.),(2e5,tiny)]])
        def produce():
            return imcn_precompute_method_d(openmc.Model(),[spec],[0.],[(1.,1.)])
        key=(0,0,1,float(2e5).hex())
    with pytest.raises(ValueError,match='UNREPRESENTABLE_POSITIVE_CDF_INCREMENT') as caught:
        produce()
    assert_diagnostic(caught.value,key)
