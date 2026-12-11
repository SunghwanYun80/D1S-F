"""Read-only source-model adapters for the ten unified fixtures.

Developer: Sunghwan Yun
Institution: KAERI

한국어: 원본 모델을 생성하고 모든 비공기 물질로 세 경로의 범위를 확장한다.
Reference call provenance is mandatory; aligned Bateman is never R2S.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from typing import Mapping, Sequence


class NeedsSource(ValueError):
    """Original input/provenance missing. / 원본 입력 또는 출처 결측."""


@dataclass
class FixtureScope:
    """Distinct mother sets and actual material domains. / 독립 모핵종 집합."""
    activation_mothers: tuple[str, ...]
    fission_mothers: tuple[str, ...]
    activation_domains: tuple
    bounding_boxes: dict
    roots: tuple
    missing_chain_nuclides: tuple[str, ...] = ()


@dataclass
class FixtureBuild:
    """Original model and source-derived schedule [s]. / 원본 모델과 조사 시간."""
    fixture: str
    model: object
    cooling_times_s: tuple[float, ...]
    irradiation_s: float
    sources: dict = field(default_factory=dict)
    constants: object = None
    reference_module: object = None
    scope: FixtureScope | None = None
    data_bindings: dict = field(default_factory=dict)


def confined_path(root: Path, value: str | Path) -> Path:
    """Resolve a project-owned path. / 프로젝트 내부 경로 검증."""
    base = root.resolve()
    path = Path(value)
    path = (base / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(base):
        raise ValueError(f'Path outside project: {path}')
    return path


@contextmanager
def preserved_process_context():
    """Restore process configuration/environment even on failure.

    한국어: 요청 단위 설정과 환경을 예외 경로에서도 원상 복원한다.
    No global configuration file is read or written.
    """
    import openmc
    config, environment = dict(openmc.config), dict(os.environ)
    try:
        yield
    finally:
        openmc.config.clear()
        openmc.config.update(config)
        os.environ.clear()
        os.environ.update(environment)


@contextmanager
def _original_modules(directory: Path, names: Sequence[str]):
    """Temporarily bind original sibling imports without source writes.

    한국어: 원본 모듈의 import 문맥을 격리하며 pyc를 생성하지 않는다.
    """
    old = {name: sys.modules.get(name) for name in names}
    old_path, bytecode = list(sys.path), sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(directory))
    try:
        for name in names:
            sys.modules.pop(name, None)
        with preserved_process_context():
            yield
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = bytecode
        for name, module in old.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _load(path: Path, name: str) -> object:
    """Load exact source bytes, never __main__. / 원본 함수만 호출한다."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise NeedsSource(f'Cannot load original source {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SOURCE_HASHES_ENV = 'D1SF_FIXTURE_SOURCE_HASHES'


def _source_hash_file(source_hashes: str | Path | None) -> Path:
    """Locate the frozen source-hash file; the argument first, then the environment.

    한국어: 원본 해시 파일 위치 — 인자, 없으면 환경 변수; 둘 다 없으면 오류.
    """
    value = source_hashes if source_hashes is not None else os.environ.get(SOURCE_HASHES_ENV)
    if not value:
        raise NeedsSource('Frozen source-hash file not given: pass source_hashes or set '
                          f'{SOURCE_HASHES_ENV}')
    path = Path(value)
    if not path.is_file():
        raise NeedsSource(f'Frozen source-hash file not found: {path} '
                          f'(source_hashes or {SOURCE_HASHES_ENV})')
    return path


def _verify_original_source(root: Path, path: Path, source_hashes: str | Path | None = None) -> None:
    """Check an available frozen source hash before import. / 원본 해시 결합."""
    contract = _source_hash_file(source_hashes)
    pins = json.loads(contract.read_text(encoding='utf-8'))['readonly_source_hashes']
    expected = pins.get(path.relative_to(root).as_posix())
    if expected is not None and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise NeedsSource(f'Original fixture source hash changed: {path}')


def build_fixture(project_root: Path, fixture: str, *, data_paths: Mapping[str, str | Path],
                  reference_variant: str = 'SS', source_hashes: str | Path | None = None) -> FixtureBuild:
    """Call original builders for all ten units; no export/transport.

    한국어: G 단계는 원본 burnup 표에서 계산하고 외부 출력 경로를 사용하지 않는다.
    """
    import openmc
    root = project_root.resolve()
    source_paths = []
    active = {}
    for label in ('chain_file', 'cross_sections'):
        if label not in data_paths:
            raise NeedsSource(f'Explicit builder data path missing: {label}')
        path = Path(data_paths[label])
        if not path.is_absolute() or not path.is_file():
            raise NeedsSource(f'Builder data path unavailable: {label}: {path}')
        active[label] = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    adaptations = []

    def bind(module: object) -> None:
        """Override paths only in this fresh builder module. / 새 문맥의 자료 경로."""
        for attribute, label in (('CHAIN_FILE_PATH', 'chain_file'), ('CHAIN', 'chain_file'),
                                 ('CROSS_SECTIONS_PATH', 'cross_sections'), ('XSEC', 'cross_sections')):
            if hasattr(module, attribute):
                adaptations.append({'module': module.__name__, 'attribute': attribute,
                                    'original': str(getattr(module, attribute)),
                                    'active': active[label]['path']})
                setattr(module, attribute, active[label]['path'])
        for label, record in active.items():
            openmc.config[label] = record['path']
    if fixture in {'B18', 'B19', 'B20', 'B21', 'B22'}:
        path = root / f'runs/repro/method_d/{fixture}/input_{fixture.lower()}_method_d.py'
        _verify_original_source(root, path, source_hashes)
        with _original_modules(path.parent, ('_unified_original_b',)):
            module = _load(path, '_unified_original_b')
            bind(module)
            model = module.build_model()
        result = FixtureBuild(fixture, model, tuple(module.T_COOL_SECONDS), float(module.IRRADIATION_TIME_S))
        source_paths = [path]
    elif fixture in {'G1', 'G2', 'G3', 'G4'}:
        if reference_variant not in {'SS', 'MS'}:
            raise ValueError('Reference variant must be SS or MS')
        directory = root / 'runs/repro/method_f'
        for source in ('constants.py', 'materials.py', 'geometry.py', f'run_repro_{reference_variant}.py'):
            _verify_original_source(root, directory/source, source_hashes)
        names = ('constants', 'materials', 'geometry', 'settings', '_unified_original_ref')
        with _original_modules(directory, names):
            modules = {name: _load(directory / f'{name}.py', name) for name in names[:4]}
            c, mat, geo, settings = (modules[n] for n in names[:4])
            for module in modules.values():
                bind(module)
            salt, beo = mat.build_salt_material(), mat.build_beo_material()
            geometry, target = geo.build_geometry(salt, beo)
            model = openmc.Model(geometry=geometry, materials=openmc.Materials([salt, beo]),
                                 settings=settings.build_settings(), tallies=settings.build_tallies(target))
            for tally in model.tallies:
                if tally.name == 'F_photon_dose_icrp74':
                    tally.name = c.ICRP74_TALLY_NAME
                elif tally.name == 'F_photon_dose_icrp116':
                    tally.name = c.ICRP116_TALLY_NAME
            ref_path = directory / f'run_repro_{reference_variant}.py'
            reference = _load(ref_path, '_unified_original_ref')
            bind(reference)
        irradiation = c.SUBCASE_BURNUP_GWD_PER_THM[fixture[0]+'-'+fixture[1:]] / c.POWER_DENSITY_GW_PER_THM * 86400.0
        result = FixtureBuild(fixture, model, tuple(c.COOLING_CUMULATIVE_SECONDS), irradiation,
                              constants=c, reference_module=reference)
        source_paths = [directory / f'{name}.py' for name in names[:4]] + [ref_path]
    elif fixture == 'BenchmarkD':
        path = root / 'verification/benchmarks/inputs/method_f/benchmark_D/scripts/benchmark_d_aligned.py'
        _verify_original_source(root, path, source_hashes)
        with _original_modules(path.parent, ('_unified_original_d',)):
            module = _load(path, '_unified_original_d')
            bind(module)
            fuel, cell, geometry = module._geom(openmc, depletable=True)
            settings = openmc.Settings()
            settings.run_mode = 'eigenvalue'
            settings.batches, settings.inactive, settings.particles = module.NBATCH, module.NINACT, module.NPART
            settings.photon_transport = True
            dose = openmc.Tally(name='mf_icrp74')
            dose.filters, dose.scores = module._dosef(openmc, cell), ['flux']
            model = openmc.Model(geometry=geometry, materials=openmc.Materials([fuel]),
                                 settings=settings, tallies=openmc.Tallies([dose]))
        result = FixtureBuild(fixture, model, tuple(module.COOL), float(module.T_IRR))
        source_paths = [path]
    else:
        raise ValueError(f'Unknown fixture {fixture}')
    result.sources = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    result.data_bindings = {'active': active, 'builder_path_adaptations': adaptations}
    result.model.materials.cross_sections = active['cross_sections']['path']
    return result


def expand_nonair_scope(build: FixtureBuild, chain: object, *,
                       energy_grid_eV: Sequence[float], air_material_ids: Sequence[int] = ()) -> FixtureScope:
    """Split mother sets before expanding depletable/domain coverage.

    Air is excluded only by explicit original material identity. These ten
    original geometries contain no air material; void cells are not materials.
    한국어: 기존 depletable=False 또는 핵분열성을 제외 조건으로 사용하지 않는다.
    """
    import openmc
    from openmc.deplete.chain import REACTIONS
    cells = tuple(c for c in build.model.geometry.get_all_cells().values() if c.fill_type == 'material')
    if not cells:
        raise NeedsSource('Original model has no material-filled domains')
    present_ids = {c.fill.id for c in cells}
    if not set(air_material_ids) <= present_ids:
        raise ValueError('Air identity does not belong to original model')
    # No caller-chosen removal is accepted for the ten no-air source models.
    if air_material_ids:
        raise ValueError('These pinned fixtures declare no air materials')
    domains = tuple(c for c in cells if c.fill.id not in air_material_ids)
    activation_mothers = tuple(sorted({n for c in domains for n in c.fill.get_nuclides()}))
    by_name = {n.name: n for n in chain.nuclides}
    fission_mothers = tuple(n for n in activation_mothers if n in by_name and
                           any(r.type == 'fission' for r in by_name[n].reactions))
    # Independent validation; there is deliberately no equality assertion.
    if not activation_mothers:
        raise NeedsSource('No material nuclides available for activation')
    if any(n not in by_name for n in fission_mothers):
        raise NeedsSource('Fission mother absent from chain')
    roots, missing = [], tuple(n for n in activation_mothers if n not in by_name)
    for name in activation_mothers:
        if name not in by_name:
            continue
        for reaction in by_name[name].reactions:
            if reaction.type == 'fission':
                if len(energy_grid_eV) == 0:
                    raise NeedsSource(f'Incident fission grid missing for {name}')
                roots.extend((name, 18, i) for i in range(len(energy_grid_eV)))
            elif reaction.type in REACTIONS:
                # Chain canonical aggregate MT; resolved levels need their own
                # candidate transport coefficient before being represented.
                roots.append((name, min(REACTIONS[reaction.type].mts), 0))
            else:
                raise NeedsSource(f'Unmapped chain reaction {name}/{reaction.type}')
    boxes, volumes = {}, {}
    for cell in domains:
        cell.fill.depletable = True
        volume = cell.volume if cell.volume is not None else cell.fill.volume  # [cm3]
        if volume is None or not math.isfinite(volume) or volume <= 0:
            raise NeedsSource(f'Original volume missing for material-filled cell {cell.id}')
        volumes[cell.fill.id] = volumes.get(cell.fill.id, 0.0) + volume
        bounds = cell.bounding_box
        if not all(math.isfinite(float(v)) for side in bounds for v in side):
            raise NeedsSource(f'Finite original domain bounds missing for cell {cell.id}')
        boxes[cell.id] = openmc.BoundingBox(*bounds)
    for cell in domains:
        cell.fill.volume = volumes[cell.fill.id]
    scope = FixtureScope(activation_mothers, fission_mothers, domains, boxes,
                         tuple(sorted(set(roots))), missing)
    build.scope = scope
    return scope


def reference_call(build: FixtureBuild, *, chain_file: str,
                   supplied_request: Mapping | None = None) -> tuple[object, dict]:
    """Build unchanged R2S call with only authorized scope changes.

    한국어: 기준 연산자 인자와 에너지 설정은 유지하고 누락된 원본은 거부한다.
    Supplied requests carry the actual original photon model and run kwargs;
    a caller assertion alone does not establish their independent provenance.
    """
    import openmc.deplete
    if build.scope is None:
        raise ValueError('Expand material scope before choosing any leg')
    scope = build.scope
    if build.fixture.startswith('G'):
        c, module = build.constants, build.reference_module
        target = next(cell for cell in scope.activation_domains if cell.name == 'G_salt_cell')
        photon_model = module._build_photon_model_and_tallies(build.model, target)
        n = getattr(module, 'N_DEPLETION_SUBSTEPS', 1)
        kwargs = dict(timesteps=[build.irradiation_s/n]*n + list(c.COOLING_TIMESTEPS_INTERVAL_SECONDS),
            source_rates=[c.ACTIVE_POWER_W]*n + list(c.COOLING_SOURCE_RATES_W), timestep_units='s',
            photon_time_indices=[n+1+j for j in range(len(c.COOLING_POINT_LABELS))],
            chain_file=chain_file, run_kwargs={}, micro_kwargs={'energies': c.ENERGIES},
            operator_kwargs={'normalization_mode': c.NORMALIZATION_MODE})
    else:
        if not supplied_request or not supplied_request.get('source_records'):
            raise NeedsSource(f'{build.fixture}: original independent R2S call provenance unavailable')
        if supplied_request.get('kind') != 'original_r2s':
            raise NeedsSource('Candidate-spectrum/Bateman proxy is not an original R2S reference')
        if 'photon_model' not in supplied_request or 'run_kwargs' not in supplied_request:
            raise NeedsSource('Original photon model and exact R2S run request required')
        photon_model = supplied_request['photon_model']
        kwargs = deepcopy(supplied_request['run_kwargs'])
        required = {'timesteps', 'source_rates', 'timestep_units', 'photon_time_indices',
                    'chain_file', 'run_kwargs', 'micro_kwargs', 'operator_kwargs'}
        if not required <= kwargs.keys() or not isinstance(kwargs['micro_kwargs'], dict):
            raise NeedsSource('Exact original R2S arguments are incomplete; API defaults cannot fill provenance')
        if str(kwargs.get('chain_file')) != str(chain_file):
            raise NeedsSource('Original reference chain does not match supplied chain')
    kwargs.setdefault('micro_kwargs', {})['nuclides'] = list(scope.activation_mothers)
    kwargs['bounding_boxes'] = scope.bounding_boxes
    manager = openmc.deplete.R2SManager(neutron_model=build.model,
        domains=list(scope.activation_domains), photon_model=photon_model)
    return manager, kwargs
