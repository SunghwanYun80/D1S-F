"""Fixture scope and reference-contract tests. / 물질 범위와 기준 인자 시험.

Developer: Sunghwan Yun
Institution: KAERI

Exact set/object identity assertions; volume tolerance fixed at 1e-12 before tests.
Original-source transport and missing references remain independently pending.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import openmc
import pytest


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> object:
    """Import the separately owned tool. / 도구 모듈 로드."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'tools'))
    return importlib.import_module('unified_fixture_adapters')


def model_and_chain(adapter: object) -> tuple:
    """Two actual OpenMC material cells with distinct mothers. / 두 물질 모델."""
    fuel, shield = openmc.Material(name='salt'), openmc.Material(name='BeO')
    fuel.add_nuclide('U235', 1.0)
    shield.add_nuclide('Be9', 1.0)
    fuel.depletable, shield.depletable = True, False
    inner, outer = openmc.Sphere(r=1), openmc.Sphere(r=2, boundary_type='vacuum')
    first = openmc.Cell(fill=fuel, region=-inner)
    second = openmc.Cell(fill=shield, region=+inner & -outer)
    first.volume, second.volume = 8.0, 17.0
    model = openmc.Model(geometry=openmc.Geometry([first, second]), materials=openmc.Materials([fuel, shield]))
    chain = SimpleNamespace(nuclides=[
        SimpleNamespace(name='U235', reactions=[SimpleNamespace(type='fission'), SimpleNamespace(type='(n,gamma)')]),
        SimpleNamespace(name='Be9', reactions=[SimpleNamespace(type='(n,2n)')])])
    return adapter.FixtureBuild('G1', model, (1.0,), 2.0), chain


def test_split_then_expand_every_material(adapter: object) -> None:
    """False depletable never excludes shield; source cell volumes retained."""
    build, chain = model_and_chain(adapter)
    scope = adapter.expand_nonair_scope(build, chain, energy_grid_eV=[1.0])
    assert scope.activation_mothers == ('Be9', 'U235')
    assert scope.fission_mothers == ('U235',)
    assert ('Be9', 16, 0) in scope.roots
    assert len(scope.activation_domains) == 2
    assert all(c.fill.depletable for c in scope.activation_domains)
    assert [c.fill.volume for c in scope.activation_domains] == [8.0, 17.0]
    assert len(scope.bounding_boxes) == 2


def test_missing_chain_and_explicit_air_identity(adapter: object) -> None:
    """Missing input cannot appear as an empty successful scope. / 결측 보존."""
    build, chain = model_and_chain(adapter)
    chain.nuclides = chain.nuclides[:1]
    scope = adapter.expand_nonair_scope(build, chain, energy_grid_eV=[1.0])
    assert scope.missing_chain_nuclides == ('Be9',)
    with pytest.raises(ValueError, match='no air'):
        adapter.expand_nonair_scope(build, chain, energy_grid_eV=[1.0],
            air_material_ids=[scope.activation_domains[1].fill.id])


@pytest.mark.parametrize('fixture', ['B18','B19','B20','B21','B22','BenchmarkD'])
def test_original_reference_required(adapter: object, fixture: str) -> None:
    """Each unavailable reference remains NEEDS_SOURCE. / 기준 원본 필수."""
    build, chain = model_and_chain(adapter)
    build.fixture = fixture
    adapter.expand_nonair_scope(build, chain, energy_grid_eV=[1.0])
    with pytest.raises(adapter.NeedsSource, match='provenance unavailable'):
        adapter.reference_call(build, chain_file='/chain.xml')
    with pytest.raises(adapter.NeedsSource, match='proxy'):
        adapter.reference_call(build, chain_file='/chain.xml',
            supplied_request={'kind': 'bateman_proxy', 'source_records': ['aligned']})


def test_supplied_reference_preserves_exact_operator_and_energy(adapter: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """All nonair domains reach unchanged supplied reference arguments."""
    import openmc.deplete
    build, chain = model_and_chain(adapter)
    build.fixture = 'B18'
    scope = adapter.expand_nonair_scope(build, chain, energy_grid_eV=[1.0])
    calls = []
    monkeypatch.setattr(openmc.deplete, 'R2SManager', lambda **kwargs: calls.append(kwargs) or object())
    original = dict(timesteps=[1.0], source_rates=[3.0], timestep_units='s', photon_time_indices=[1],
        chain_file='/chain.xml', run_kwargs={}, micro_kwargs={'energies': 'original-grid', 'nuclides': ['U235']},
        operator_kwargs={'normalization_mode': 'original-mode', 'fission_q': {'U235': 193e6}})
    request = dict(kind='original_r2s', source_records=['original-call-hash'],
                   photon_model=object(), run_kwargs=original)
    manager, kwargs = adapter.reference_call(build, chain_file='/chain.xml', supplied_request=request)
    assert kwargs['operator_kwargs'] == original['operator_kwargs']
    assert kwargs['micro_kwargs']['energies'] == 'original-grid'
    assert kwargs['micro_kwargs']['nuclides'] == list(scope.activation_mothers)
    assert original['micro_kwargs']['nuclides'] == ['U235']
    assert calls[0]['domains'] == list(scope.activation_domains)
    assert set(kwargs['bounding_boxes']) == {c.id for c in scope.activation_domains}


def test_path_confined(adapter: object, tmp_path: Path) -> None:
    """Outputs cannot reuse historical external roots. / 외부 출력 차단."""
    assert adapter.confined_path(tmp_path, 'run') == tmp_path/'run'
    with pytest.raises(ValueError, match='outside'):
        adapter.confined_path(tmp_path, '../outside')


@pytest.mark.parametrize('fixture', ['B18','B19','B20','B21','B22','G1','G2','G3','G4','BenchmarkD'])
def test_original_ten_model_builders(adapter: object, fixture: str) -> None:
    """Exercise source builders; synthetic chain tests scope only, not physics.

    한국어: 원본 열 모델의 실제 물질/체적을 보존하는 범위 시험이다.
    """
    source_hashes = os.environ.get('D1SF_FIXTURE_SOURCE_HASHES')
    if not source_hashes or not Path(source_hashes).is_file():
        pytest.skip('Frozen source-hash file not available: set D1SF_FIXTURE_SOURCE_HASHES '
                    'to the file that pins the original builder sources.')
    root = Path(__file__).resolve().parents[4]
    data_paths = {key: openmc.config.get(key) or os.environ[env]
                  for key, env in [('chain_file', 'OPENMC_CHAIN_FILE'),
                                   ('cross_sections', 'OPENMC_CROSS_SECTIONS')]}
    original_config, original_environment = dict(openmc.config), dict(os.environ)
    build = adapter.build_fixture(root, fixture, data_paths=data_paths)
    assert dict(openmc.config) == original_config
    restored = dict(os.environ) == original_environment
    assert restored, 'Original builder leaked environment'
    assert build.data_bindings['active']['cross_sections']['path'] == str(data_paths['cross_sections'])
    if fixture == 'B19':
        adaptations = build.data_bindings['builder_path_adaptations']
        assert any(item['attribute'] == 'CROSS_SECTIONS_PATH' and
                   item['active'] == str(data_paths['cross_sections']) for item in adaptations)
    cells = tuple(c for c in build.model.geometry.get_all_cells().values() if c.fill_type == 'material')
    original = {c.id: (c.volume if c.volume is not None else c.fill.volume) for c in cells}
    names = {n for c in cells for n in c.fill.get_nuclides()}
    chain = SimpleNamespace(nuclides=[SimpleNamespace(name=n,
        reactions=[SimpleNamespace(type='fission' if n in {'U235', 'U238'} else '(n,gamma)')])
        for n in names])
    scope = adapter.expand_nonair_scope(build, chain, energy_grid_eV=[1.0])
    assert {c.id for c in scope.activation_domains} == set(original)
    assert set(scope.activation_mothers) == names
    assert all(c.fill.depletable for c in scope.activation_domains)
    for cell in scope.activation_domains:
        assert cell.fill.volume == pytest.approx(original[cell.id], rel=1e-12, abs=0.0)
    if fixture.startswith('G'):
        assert {c.name for c in cells} == {'G_salt_cell', 'G_beo_shield_cell'}
        assert build.irradiation_s == {'G1': 21600.0, 'G2': 216000.0, 'G3': 2160000.0, 'G4': 21600000.0}[fixture]
