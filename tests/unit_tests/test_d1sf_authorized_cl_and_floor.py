"""Cl projection and signed CRAM16 controls.

Developer: Sunghwan Yun
Institution: KAERI

Synthetic certificates test the API and cannot certify a physical G model.
"""
from copy import deepcopy
import hashlib
import json
import math

import numpy as np
import pytest
import scipy.sparse as sp
import openmc
from openmc.deplete import Chain, Nuclide
from openmc.deplete.nuclide import ReactionTuple, DecayTuple, FissionYieldDistribution
from openmc.deplete.d1s_unified_history import HistoryInput
from openmc.deplete.d1s_method_f_precompute import (
    _cram16_normalized_inventory, prepare_fission_tallies, prepare_unified_tallies,
    _response_null_kernel_record, evaluate_correction_factors,
)
from openmc.deplete.d1s import (
    _marshal_unified_precompute, freeze_unified_source_normalization,
    freeze_unified_factors, unified_source_readiness,
)


def pin(path):
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, allow_nan=False,
        separators=(',', ':')).encode()).hexdigest()


@pytest.mark.parametrize('seed', [1e-30, -1e-30, 0.])
def test_cram16_irradiation_signed_component_reference(seed):
    got = _cram16_normalized_inventory(sp.csr_matrix([[-1.]]), np.array([seed]), 1.)[0]
    expected = seed * (-math.expm1(-1.))
    assert got == pytest.approx(expected, rel=2e-11, abs=0.)
    if seed:
        assert got != 0. and math.copysign(1., got) == math.copysign(1., seed)


@pytest.mark.parametrize('seed', [1e-7, -1e-7])
def test_cram16_legacy_cooling_independent_of_irradiation_floor(monkeypatch, seed):
    chain = Chain()
    parent, emitter = Nuclide('U235'), Nuclide('Co60')
    parent.reactions = [ReactionTuple('fission', None, 0., 1.)]
    parent.yield_data = FissionYieldDistribution({1.: {'Co60': seed}})
    emitter.half_life = math.log(2.)
    chain.nuclides = [parent, emitter]
    monkeypatch.setattr(openmc.data, 'decay_photon_energy',
        lambda name: openmc.stats.Discrete([1e5], [1.]) if name == 'Co60' else None)
    table = prepare_fission_tallies(t_irr=1., cooling_times=[20.], parents=['U235'],
        energy_grid_eV=[1.], chain_file=chain, a_min=0.,
        support_policy='absolute_legacy_v1', broadcast=False)
    expected = seed*(-math.expm1(-1.))*math.exp(-20.)
    record = next(iter(table.diagnostics.support_policy.values()))
    assert len(record['complete_envelopes']) == 1
    assert record['complete_envelopes'][0] == pytest.approx(expected, rel=2e-6, abs=0.)
    assert record['complete_envelopes'][0] != 0.


def mixed_fixture(tmp_path):
    roots = (('Co59', 102, 0), ('Cl37', 17, 0))
    names = ['Cl37', 'Cl35', 'Co59', 'Co60', 'Ni60']
    chain = Chain()
    chain.nuclides = [Nuclide(n) for n in names]
    by = {n.name: n for n in chain.nuclides}
    by['Cl37'].reactions = [ReactionTuple('(n,3n)', 'Cl35', 0., 1.)]
    by['Co59'].reactions = [ReactionTuple('(n,gamma)', 'Co60', 0., 1.)]
    by['Co60'].half_life = math.log(2.)
    by['Co60'].decay_modes = [DecayTuple('beta-', 'Ni60', 1.)]
    by['Co60'].sources['photon'] = openmc.stats.Discrete([1e5], [1.])
    chain_path = tmp_path/'chain.xml'
    chain.export_to_xml(chain_path)
    evidence = tmp_path/'synthetic_api_only.dat'
    evidence.write_text('synthetic complete stable seed proof fixture; not production evidence')
    categories = {'fixture','material','source','settings','geometry','neutron_data',
                  'model_source','candidate_applicability','operator','seed','emission','response'}
    domain = {'scope_id':'unit:mixed', 'roots':[list(r) for r in roots], 'edges_s':[0.,1.],
        'model':'fixed_decay_only_nonfeedback', 'zero_root_kernel_initial_condition':True,
        'complete_pre_cutoff_decay_photon_response':True,
        'fixture_id':'synthetic_cl_mixed', 'model_revision':'unit1', 'response_scope_id':'complete_photons',
        'cooling_times_s':[0.,1.],
        'bindings':{k:[pin(evidence)] for k in categories}}
    domain['bindings']['chain'] = [pin(chain_path)]
    # Independent explicit five-state matrix, stable seed and complete emission rows.
    kernel = {'model':'fixed_decay_only_nonfeedback', 'zero_root_kernel_initial_condition':True,
        'chain_sha256':pin(chain_path)['sha256'],
        'operator_sha256':digest([names,[0,0,0,0,2,2],[3,4],[-1.,1.]]),
        'seed_sha256':digest([names,[0.,1.,0.,0.,0.]]),
        'emission_sha256':digest([[n,1. if n=='Co60' else 0.,[(1e5,1.)] if n=='Co60' else []] for n in names]),
        'structural_scope':'complete_stable_seed_zero_operator_columns_no_photon_lines'}
    certificate = {'schema':'d1sf.response_null.v1', 'kind':'complete_decay_photon_response_null',
        'root':list(roots[1]), 'domain':domain, 'kernel':kernel,
        'proof':pin(evidence), 'review':pin(evidence), 'definition':pin(evidence)}
    history = HistoryInput('reference_supplied','unit:mixed',[0.,1.],
        {roots[0]:[1.],roots[1]:None}, {roots[0]:1.,roots[1]:None},
        {'response_null_domain':domain}, status='RESPONSE_READY',
        response_null_roots={roots[1]:certificate})
    return roots, history, chain_path


def test_cl_mixed_actual_producer_marshal_restored_rate_and_identity(tmp_path):
    roots, history, chain = mixed_fixture(tmp_path)
    assert history.shapes(roots)[roots[1]] is None
    table = prepare_unified_tallies(roots=roots,history=history,chain_file=chain,
        cooling_times=[0.,1.],broadcast=False)
    group = (170370,17,0)
    assert table.A_bar[group] == 0. and table.support_index[group] == []
    assert table._kernel_state['terminal'][group] is None
    assert table._kernel_state['source_zero_evidence']['per_root'][group] is None
    assert table.factors and unified_source_readiness(table)['status'] == 'RESPONSE_READY'
    basis = table.basis_id
    arrays = _marshal_unified_precompute(table)
    assert arrays and table.basis_id == basis
    frozen = freeze_unified_factors(table,0)
    assert frozen.basis_id == basis
    norm = freeze_unified_source_normalization(table,2.,2.,{roots[0]:1.,roots[1]:None},
        source_records=[{'synthetic':'unit'}],rtol=0.,atol=0.)
    assert norm.qualification_scope == 'PHOTON_RESPONSE_ONLY'
    assert dict((row[0],row[1:]) for row in norm.roots)[roots[1]] == (None,None,None)
    assert norm.response_null_roots and table.basis_id == basis
    assert evaluate_correction_factors(table,[0.,1.]).basis_id == basis
    with pytest.raises(ValueError,match='UNKNOWN'):
        freeze_unified_source_normalization(table,2.,2.,{roots[0]:1.,roots[1]:0.},
            source_records=[{'synthetic':'unit'}],rtol=0.,atol=0.)
    with pytest.raises(ValueError,match='restored rate mismatch'):
        freeze_unified_source_normalization(table,2.,2.,{roots[0]:2.,roots[1]:None},
            source_records=[{'synthetic':'unit'}],rtol=0.,atol=0.)


@pytest.mark.parametrize('change', ['ordinary_unknown','dummy_zero','wrong_root','wrong_scope','stale_proof'])
def test_cl_retained_rejections(tmp_path,change):
    roots, history, chain = mixed_fixture(tmp_path)
    if change=='ordinary_unknown':
        history.response_null_roots={};history.status='READY'
    elif change=='dummy_zero':
        history.reference_rates_per_s[roots[1]]=0.
    elif change=='wrong_root':
        history.response_null_roots[roots[1]]['root']=['O16',16,0]
    elif change=='wrong_scope':
        history.scope_id='different'
    else:
        (tmp_path/'synthetic_api_only.dat').write_text('changed')
    with pytest.raises((ValueError,TypeError)):
        prepare_unified_tallies(roots=roots,history=history,chain_file=chain,
            cooling_times=[0.,1.],broadcast=False)


@pytest.mark.parametrize('variant',['emitter','tiny_feed'])
def test_cl_actual_kernel_rejects_emission_and_tiny_feed(variant):
    matrix=sp.csr_matrix((2,2)); lambdas=np.zeros(2); lines={'Cl35':[],'O15':[]}
    if variant=='emitter':
        lambdas[0]=1.;lines['Cl35']=[(1e5,1.)]
    else:
        matrix=sp.csr_matrix([[0.,0.],[2.**-1074,0.]])
    with pytest.raises(ValueError,match='photon-null'):
        _response_null_kernel_record(matrix,['Cl35','O15'],[1.,0.],lines,lambdas,'a'*64)


def test_cram16_segment_and_scale_contract():
    from openmc.deplete.cram import Cram16Solver
    matrix = sp.csr_matrix([[-1.]])
    for scale in [1., 1e-30, -1e-30]:
        half = _cram16_normalized_inventory(matrix, np.array([scale]), .5)
        joined = Cram16Solver(matrix, half, .5) + half
        full = _cram16_normalized_inventory(matrix, np.array([scale]), 1.)
        expected = scale * (-math.expm1(-1.))
        assert joined[0] == pytest.approx(expected, rel=2e-11, abs=0.)
        assert full[0] == pytest.approx(expected, rel=2e-11, abs=0.)


def test_cl_actual_driver_preparation_forwards_typed_scope(tmp_path):
    from openmc.deplete.d1s_unified_driver import prepare_unified_driver
    roots, history, chain = mixed_fixture(tmp_path)
    model = openmc.Model()
    dose = openmc.Tally(name='original_detector')
    dose.filters = [openmc.ParticleFilter(['photon']),
                    openmc.EnergyFunctionFilter([1.,1e6],[1.,1.])]
    dose.scores = ['flux']
    model.tallies = openmc.Tallies([dose])
    request = dict(mode=history.mode, scope_id=history.scope_id, edges_s=history.edges_s,
        rates_per_s=history.rates_per_s, reference_rates_per_s=history.reference_rates_per_s,
        source_records=history.source_records, status=history.status,
        response_null_roots=history.response_null_roots)
    table, frozen, doses = prepare_unified_driver(model,roots=roots,history_request=request,
        cooling_times=[0.,1.],chain_file=chain)
    assert len(frozen)==2 and len(doses)==1
    assert table.history.rates_per_s[roots[1]] is None
    assert table.A_bar[(170370,17,0)]==0. and table.support_index[(170370,17,0)]==[]
