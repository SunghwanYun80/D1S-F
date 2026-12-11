"""Supplemental producer-seam tests; compiled evidence remains independent.

Developer: Sunghwan Yun
Institution: KAERI

한국어: 실제 수집 함수의 분기 시험이며 가짜 자료는 수송 검증이 아니다.
Frozen before execution: two active batches, exact integer expectations;
floating assertions use rtol=1e-12, atol=1e-14 (no physics-acceptance meaning).
"""
from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
import importlib
import hashlib
import json
import math
import os

import numpy as np
import pytest

from openmc.deplete import d1s_unified_driver as driver
from openmc.deplete.d1s import FrozenUnifiedFactors, UnifiedBatchScores, reduce_unified_batch_scores

KEYS = ((280580, 103, 270580, 0, 0), (922350, 18, 531350, 0, 0))
BASIS = 'a'*64
RTOL, ATOL = 1e-12, 1e-14


class LiveSeam:
    """Mutable lib-like SUM storage, deliberately cleared VALUE. / 공유 버퍼."""
    def __init__(self, rows: list, increments: list | None = None, reduced: bool = True) -> None:
        self.settings = SimpleNamespace(reduce_tallies=reduced)
        self.tally = SimpleNamespace(filters=[SimpleNamespace(id=4, n_bins=2)],
            scores=['flux'], nuclides=['total'], results=np.zeros((2, 1, 3)), num_realizations=0)
        self.tallies = {7: self.tally}
        self.rows = rows
        self.increments = increments or [1]*len(rows)
        self.initialized = self.finalized = False
        self.batch = 0

    def master(self) -> bool:
        """Return master. / 주 프로세스."""
        return True

    def simulation_init(self) -> None:
        """Mark real-entry seam. / 초기화 경로."""
        self.initialized = True

    def simulation_finalize(self) -> None:
        """Mark cleanup seam. / 종료 경로."""
        self.finalized = True

    def iter_batches(self):
        """Yield terminal batch too. / 최종 배치 포함."""
        for self.batch, (row, delta) in enumerate(zip(self.rows, self.increments), 1):
            self.tally.results[:, 0, 1] += row
            self.tally.num_realizations += delta
            yield

    def current_batch(self) -> int:
        """Current batch index. / 배치 번호."""
        return self.batch


def binding() -> dict:
    """Frozen key/score order. / 고정 순서."""
    return {7: dict(keys=KEYS, filter_ids=(4,), filter_bins=(2,), scores=('flux',))}


@pytest.mark.parametrize('rows,expected_std', [([[1, 1], [3, 3]], 3.0), ([[1, 3], [3, 1]], 1.0)])
def test_live_sum_delta_feeds_real_reducer(rows: list, expected_std: float) -> None:
    """Unequal factors preserve positive/negative covariance. / 공분산 보존."""
    lib = LiveSeam([[0, 0]]+rows, [0, 1, 1])
    record = driver.collect_unified_batches(lib, [7], expected_keys=binding(), basis_id=BASIS)
    assert lib.initialized and lib.finalized and record.status == 'CAPTURED'
    item = record.tallies[7]
    assert item['batch_ids'] == [2, 3] and item['realization_ids'] == [1, 2]
    assert item['conservation'] and item['final_count'] == 2
    values = np.asarray(item['scores'])[:, :, 0]
    np.testing.assert_allclose(values, rows, rtol=RTOL, atol=ATOL)
    result = reduce_unified_batch_scores(UnifiedBatchScores(KEYS, BASIS, values),
        FrozenUnifiedFactors(KEYS, BASIS, (1.0, 2.0)), 1.0)
    assert result.std_dev == pytest.approx(expected_std, rel=RTOL, abs=ATOL)
    lib.tally.results[:] = 999.0
    np.testing.assert_allclose(item['scores'], np.asarray(rows)[:, :, None], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize('increments,status', [([2], 'UNSUPPORTED'), ([-1], 'UNSUPPORTED'), ([0], 'NEEDS_REALIZATIONS')])
def test_count_verdicts(increments: list, status: str) -> None:
    """Bad count and absent realizations are not captured. / 횟수 상태 시험."""
    lib = LiveSeam([[0, 0]], increments)
    got = driver.collect_unified_batches(lib, [7], expected_keys=binding(), basis_id=BASIS)
    assert got.status == status and lib.finalized


def test_missing_wrong_layout_and_unsupported() -> None:
    """Exercise each missing/malformed producer verdict. / 결측 및 형상 오류."""
    lib = LiveSeam([[1, 2]], reduced=False)
    assert driver.collect_unified_batches(lib, [7], expected_keys=binding(), basis_id=BASIS).status == 'UNSUPPORTED'
    assert not lib.initialized
    assert driver.collect_unified_batches(lib, [], expected_keys={}, basis_id='').status == 'NEEDS_VERIFICATION'
    lib = LiveSeam([[1, 2]])
    lib.tally.scores = ['wrong']
    assert driver.collect_unified_batches(lib, [7], expected_keys=binding(), basis_id=BASIS).status == 'NEEDS_VERIFICATION'
    assert lib.finalized


def test_inactive_sum_change_is_not_a_batch() -> None:
    """Reject accidental inactive accumulation. / 비활성 누적 오류."""
    lib = LiveSeam([[1, 0]], [0])
    result = driver.collect_unified_batches(lib, [7], expected_keys=binding(), basis_id=BASIS)
    assert result.status == 'NEEDS_VERIFICATION' and 'without a realization' in result.reason


def test_cli_entry_reaches_predictive_and_new_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Actual execute_request calls the unified driver -> the precompute producer; seam spies are supplemental.

    한국어: CLI 생산자 경로가 새로운 커널에 도달함을 확인한다.
    """
    import openmc
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'tools'))
    cli = importlib.import_module('run_unified_fixture')
    calls = []
    model = openmc.Model()
    model.materials = openmc.Materials()
    dose = openmc.Tally(name='original_detector')
    dose.filters = [openmc.ParticleFilter(['photon']), openmc.EnergyFunctionFilter([1, 2], [1, 1])]
    dose.scores = ['flux']
    model.tallies = openmc.Tallies([dose])
    roots = (('Ni58', 103, 0),)
    build = SimpleNamespace(model=model, sources={}, data_bindings={}, irradiation_s=2.0, cooling_times_s=(1.0,))
    scope = SimpleNamespace(roots=roots, activation_mothers=('Ni58',), fission_mothers=(),
                            activation_domains=(), missing_chain_nuclides=())
    monkeypatch.setattr(cli, '_checked_data', lambda *a: Path('/data/chain.xml'))
    monkeypatch.setattr(cli, 'build_fixture', lambda *a, **k: build)
    monkeypatch.setattr(cli, 'expand_nonair_scope', lambda *a, **k: scope)
    monkeypatch.setattr(openmc.deplete.Chain, 'from_xml', lambda *a: object())
    history = SimpleNamespace(mode='predictive', shapes=lambda r: calls.append(('shapes', r)))
    def generate(**kwargs: object) -> object:
        """Spy required generator call. / 이력 생성 호출."""
        calls.append(('predictive', kwargs['roots']))
        return history
    def prepare(*args: object, **kwargs: object) -> object:
        """Spy new kernel and forbid legacy substitution. / 새 커널 호출."""
        calls.append(('unified', kwargs['roots']))
        return SimpleNamespace(basis_id=BASIS, history=history)
    monkeypatch.setattr(driver, 'generate_predictive_history', generate)
    monkeypatch.setattr(driver, 'prepare_unified_tallies', prepare)
    monkeypatch.setattr(driver, 'freeze_unified_factors', lambda *a: object())
    monkeypatch.setattr(driver, 'unified_source_readiness', lambda *a: {'status': 'READY'})
    monkeypatch.setattr(openmc.deplete.d1s, 'unified_source_readiness', lambda *a: {'status': 'READY'})
    def tally_factory(table: object, **kwargs: object) -> tuple:
        """Minimal dose setup seam. / 선량 설정 경로."""
        tally = openmc.Tally(name=kwargs['name'])
        kwargs['tallies'].append(tally)
        return tally, kwargs['tallies']
    monkeypatch.setattr(driver, 'prepare_fission_dose_tallies', tally_factory)
    config_before, environment_before = dict(openmc.config), dict(os.environ)
    result = cli.execute_request(Path('/project'), 'B18', 'unified', {})
    assert dict(openmc.config) == config_before
    restored = dict(os.environ) == environment_before
    assert restored, 'Process environment leaked from CLI request'
    assert result['status'] == 'PREPARED'
    assert calls == [('predictive', roots), ('shapes', roots), ('unified', roots)]


def test_missing_predictive_inputs_reach_actual_provider() -> None:
    """No empty provider can become a legacy/constant result. / 결측 차단."""
    with pytest.raises(ValueError, match='NOT_READY'):
        driver.prepare_unified_driver(SimpleNamespace(), roots=(('Ni58', 103, 0),),
            history_request=dict(initial_inventory_atoms=None, parent_decay_matrix=None,
                candidate_rate_coefficients_per_s=None, edges_s=[0, 1],
                reference_rates_per_s={}, source_records={}),
            cooling_times=[1], chain_file=None)


def _source_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str) -> tuple:
    """Build actual chain/history inputs for the public request route.

    한국어: 이력 생성, 사슬 풀이, 준비상태 판정을 대체하지 않는 시험 입력이다.
    Only the campaign model builder is replaced by a bounded unit geometry.
    """
    import openmc
    from openmc.deplete import Chain, Nuclide
    from openmc.deplete.nuclide import ReactionTuple, DecayTuple
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'tools'))
    cli = importlib.import_module('run_unified_fixture')
    adapter = importlib.import_module('unified_fixture_adapters')
    chain = Chain()
    parent, emitter, stable = Nuclide('Co59'), Nuclide('Co60'), Nuclide('Ni60')
    parent.reactions = [ReactionTuple('(n,gamma)', 'Co60', 0.0, 1.0)]
    emitter.half_life = math.log(2.0)
    emitter.decay_modes = [DecayTuple('beta-', 'Ni60', 1.0)]
    if scenario != 'missing_photon':
        emitter.sources['photon'] = openmc.stats.Discrete([1e6], [1.0])
    chain.nuclides = [parent, emitter, stable]
    chain_path = tmp_path/'chain.xml'
    chain.export_to_xml(chain_path)
    xsec_path = tmp_path/'cross_sections.xml'
    xsec_path.write_text('<cross_sections/>', encoding='utf-8')
    irradiation = 0.0 if scenario == 'zero_irradiation' else 1.0
    edges = [0.0] if irradiation == 0.0 else [0.0, irradiation]
    coeffs = [] if irradiation == 0.0 else [0.0 if scenario == 'zero_history' else 1.0]

    def model_builder(*args: object, **kwargs: object) -> object:
        """Small actual model; poison environment to test restoration. / 작은 모델."""
        assert kwargs['data_paths'] == {'chain_file': chain_path, 'cross_sections': xsec_path}
        material = openmc.Material(name='cobalt')
        material.add_nuclide('Co59', 1.0)
        material.set_density('g/cm3', 1.0)
        cell = openmc.Cell(fill=material, region=-openmc.Sphere(r=1.0, boundary_type='vacuum'))
        cell.volume = 4.0*math.pi/3.0
        model = openmc.Model(geometry=openmc.Geometry([cell]), materials=openmc.Materials([material]))
        if scenario == 'ready':
            dose = openmc.Tally(name='unit_dose')
            dose.filters = [openmc.CellFilter([cell]), openmc.ParticleFilter(['photon']),
                            openmc.EnergyFunctionFilter([1e5, 2e6], [1.0, 1.0])]
            dose.scores = ['flux']
            model.tallies = openmc.Tallies([dose])
        os.environ['D1SF_REQUEST_SCOPE_PROBE'] = 'temporary'
        return adapter.FixtureBuild('B18', model, (1.0,), irradiation)

    monkeypatch.setattr(cli, 'build_fixture', model_builder)
    def no_transport(*args: object, **kwargs: object) -> object:
        """Every empty-support outcome must avoid runtime. / 수송 호출 금지."""
        raise AssertionError('Empty-support request reached transport/tally factory')
    monkeypatch.setattr(cli, '_runtime', no_transport)
    if scenario != 'ready':
        monkeypatch.setattr(driver, 'prepare_fission_dose_tallies', no_transport)
    root = ['Co59', 102, 0]
    chain_record = {'path': str(chain_path), 'sha256': hashlib.sha256(chain_path.read_bytes()).hexdigest()}
    request = dict(chain=chain_record,
        cross_sections={'path': str(xsec_path), 'sha256': hashlib.sha256(xsec_path.read_bytes()).hexdigest()},
        history=dict(mode='predictive', initial_inventory_atoms={'Co59': 1.0}, parent_decay_matrix=[[0.0]],
            coefficients=[{'root': root, 'values': coeffs}], edges_s=edges,
            reference_rates=[{'root': root, 'value': 1.0}],
            source_records={'origin': 'candidate', 'scope_id': 'unit:one-material',
                'producer_path': __file__, 'producer_revision': 'unit-test-revision',
                'inputs': [chain_record], 'units': {'inventory':'atoms','coefficient':'1/s','rate':'events/s'},
                'parent_basis':['Co59']}))
    if scenario == 'cutoff':
        request['relative_cutoff'] = 1.0  # Planted complete omission, never a physics threshold.
        # Under the production default support policy a line is kept when its envelope
        # exceeds relative_cutoff times the envelope sum; no line exceeds the whole sum.
    return cli, request


@pytest.mark.parametrize('scenario,expected', [
    ('zero_irradiation', 'COMPUTED_SOURCE_ZERO'), ('zero_history', 'COMPUTED_SOURCE_ZERO'),
    ('cutoff', 'NEEDS_SOURCE'), ('missing_photon', 'NEEDS_SOURCE')])
def test_actual_request_empty_support_predicates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 scenario: str, expected: str) -> None:
    """Reach actual precompute/reduction zero predicates from execute_request, with no runtime.

    한국어: 계산된 영원천과 절단/결측을 실제 생산 경로에서 구분한다.
    All expected statuses are frozen before the independent target evaluation.
    """
    import openmc
    cli, request = _source_request(tmp_path, monkeypatch, scenario)
    config_before, environment_before = dict(openmc.config), dict(os.environ)
    # Sequential requests must see the same pre-existing process state.
    for _ in range(2):
        result = cli.execute_request(tmp_path, 'B18', 'unified', request, run=True)
        assert result['status'] == expected
        assert result['tally_ids'] == []
        assert result['source_readiness']['basis_id'] == result['basis_id']
        if expected == 'COMPUTED_SOURCE_ZERO':
            assert result['modeled_source_contribution']['classification'] == 'C0'
            assert result['modeled_source_contribution']['mean'] == 0.0
        else:
            assert 'modeled_source_contribution' not in result
        assert dict(openmc.config) == config_before
        restored = dict(os.environ) == environment_before
        assert restored, 'Process environment leaked after successful request'
    del request['history']['coefficients']
    with pytest.raises(ValueError, match='NOT_READY'):
        cli.execute_request(tmp_path, 'B18', 'unified', request)
    assert dict(openmc.config) == config_before
    restored = dict(os.environ) == environment_before
    assert restored, 'Process environment leaked after failed request'


# Expectations frozen before evaluation: exact status/key/return-code
# checks, two sequential main calls per case; no new numerical tolerance.
@pytest.mark.parametrize('scenario,status,readiness,reason,exit_code', [
    ('ready', 'PREPARED', 'READY', None, 0),
    ('zero_history', 'COMPUTED_SOURCE_ZERO', 'COMPUTED_SOURCE_ZERO', 'zero_root_history', 0),
    ('zero_irradiation', 'COMPUTED_SOURCE_ZERO', 'COMPUTED_SOURCE_ZERO', 'zero_irradiation', 0),
    ('cutoff', 'NEEDS_SOURCE', 'NEEDS_SOURCE', None, 2),
    ('missing_photon', 'NEEDS_SOURCE', 'NEEDS_SOURCE', None, 2),
])
def test_main_serializes_actual_producer_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str], scenario: str, status: str,
        readiness: str, reason: str | None, exit_code: int) -> None:
    """Run main -> execute_request -> real precompute/reduction and parse actual JSON output.

    한국어: 실제 CLI의 stdout/파일 직렬화와 모핵종·반응·에너지 정체성을 확인한다.
    Readiness, predictive generator, kernel and tally factory are real on READY.
    """
    import openmc
    cli, request = _source_request(tmp_path, monkeypatch, scenario)
    request['output'] = 'result.json'
    request_path = tmp_path/'request.json'
    request_path.write_text(json.dumps(request), encoding='utf-8')
    config_before, environment_before = dict(openmc.config), dict(os.environ)
    for _ in range(2):
        code = cli.main(['--project-root', str(tmp_path), '--fixture', 'B18',
                         '--leg', 'unified', '--request', str(request_path)])
        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        saved = json.loads((tmp_path/'result.json').read_text(encoding='utf-8'))
        assert code == exit_code and payload == saved
        assert payload['status'] == status
        assert payload['source_readiness']['status'] == readiness
        assert payload['source_readiness']['basis_id'] == payload['basis_id']
        records = payload['source_readiness']['source_zero_evidence']['per_root']['key_records']
        assert records == [{'key': [270590, 102, 0], 'value': reason}]
        assert all(isinstance(component, int) for component in records[0]['key'])
        if readiness == 'READY':
            assert len(payload['tally_ids']) == 1
        else:
            assert payload['tally_ids'] == []
        assert dict(openmc.config) == config_before
        restored = dict(os.environ) == environment_before
        assert restored, 'Process environment leaked across serialized CLI requests'


def test_json_encoding_preserves_original_tuple_keyed_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Output conversion copies evidence and preserves distinct reactions. / 키 보존."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'tools'))
    cli = importlib.import_module('run_unified_fixture')
    roots = {(270590, 102, 0): 'zero_root_history', (270590, 103, 0): None}
    original = {'basis_id': BASIS, 'per_root': roots}
    encoded = cli._json_output(original)
    assert encoded['per_root']['key_records'] == [
        {'key': [270590, 102, 0], 'value': 'zero_root_history'},
        {'key': [270590, 103, 0], 'value': None}]
    assert original['basis_id'] == BASIS and original['per_root'] is roots
    assert tuple(roots) == ((270590, 102, 0), (270590, 103, 0))
