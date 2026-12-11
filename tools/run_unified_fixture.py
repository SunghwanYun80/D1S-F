#!/usr/bin/env python3
"""Explicit three-leg entry; build/validate unless --run is supplied.

Developer: Sunghwan Yun
Institution: KAERI

한국어: 원본 모델과 출처를 결합하고 예측 통합 커널을 실제 호출한다.
This entry does not establish verification-gate completion or authorize a campaign.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import argparse
from typing import Mapping, Sequence

from unified_fixture_adapters import (NeedsSource, build_fixture, confined_path,
                                      expand_nonair_scope, reference_call, preserved_process_context)


def _root_map(rows: Sequence[Mapping] | None, field: str) -> dict | None:
    """Decode JSON root-key records without lossy string keys. / 루트 키 복원."""
    if rows is None:
        return None
    result = {}
    for row in rows:
        root = tuple(row['root'])
        if root in result:
            raise ValueError(f'Duplicate root {root}')
        result[root] = row[field]
    return result


def _history_request(request: Mapping, roots: Sequence, irradiation_s: float) -> dict:
    """Normalize request encoding, never fabricate rates. / 입력 표현만 변환."""
    raw = dict(request.get('history', {}))
    mode = raw.get('mode', 'predictive')
    edges = raw.get('edges_s', [0.0, irradiation_s] if irradiation_s else [0.0])
    if not edges or float(edges[-1]) != irradiation_s:
        raise ValueError('History endpoint differs from original irradiation duration')
    certificates = dict(
        certified_zero_roots=_root_map(raw.get('certified_zero_roots'), 'certificate') or {},
        response_null_roots=_root_map(raw.get('response_null_roots'), 'certificate') or {})
    if mode == 'predictive':
        return dict(mode=mode, **certificates, initial_inventory_atoms=raw.get('initial_inventory_atoms'),
            parent_decay_matrix=raw.get('parent_decay_matrix'),
            candidate_rate_coefficients_per_s=_root_map(raw.get('coefficients'), 'values'),
            edges_s=edges, reference_rates_per_s=_root_map(raw.get('reference_rates'), 'value') or {},
            source_records=raw.get('source_records', {}))
    return dict(mode=mode, **certificates, status=raw.get('status', 'READY'),
        scope_id=raw.get('scope_id', ''), edges_s=edges,
        rates_per_s=_root_map(raw.get('rates'), 'values') or {},
        reference_rates_per_s=_root_map(raw.get('reference_rates'), 'value') or {},
        source_records=raw.get('source_records', {}),
        event_representation=raw.get('event_representation', 'exogenous'))


def _checked_data(record: Mapping | None, label: str) -> Path:
    """Read exact named input and hash. / 명시된 자료와 해시 확인."""
    if not record or not record.get('path') or not record.get('sha256'):
        raise NeedsSource(f'Missing {label} path/hash')
    path = Path(record['path'])
    if not path.is_absolute() or not path.is_file():
        raise NeedsSource(f'Missing absolute {label} input: {path}')
    if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise NeedsSource(f'{label} hash differs from the request')
    return path


def _reference_request(root: Path, raw: Mapping | None) -> dict | None:
    """Load supplied original photon model/call provenance. / 원본 기준 입력."""
    if not raw:
        return None
    import openmc
    original = _checked_data(raw.get('original_call'), 'original R2S call')
    if original.name == 'benchmark_d_aligned.py' or raw.get('kind') != 'original_r2s':
        raise NeedsSource('Aligned candidate-spectrum proxy is not independent R2S')
    photon_path = _checked_data(raw.get('photon_model'), 'original reference photon model')
    return dict(kind='original_r2s', source_records=[raw['original_call'], raw['photon_model']],
        photon_model=openmc.Model.from_model_xml(photon_path), run_kwargs=raw['run_kwargs'])


def _runtime(request: Mapping, project_root: Path) -> tuple[object, Path]:
    """Bind runtime binary and existing 10/10 launch. / 실제 실행 파일 결합."""
    import openmc.lib as lib
    from mpi4py import MPI
    if MPI.COMM_WORLD.size != 10 or os.environ.get('OMP_NUM_THREADS') != '10':
        raise ValueError('Runtime requires an attached MPI=10 / OMP=10 launch')
    expected = request.get('runtime_library_sha256')
    actual = Path(lib._dll._name).resolve()
    if not expected or hashlib.sha256(actual.read_bytes()).hexdigest() != expected:
        raise NeedsSource('Actual loaded library is not bound to the requested SHA256')
    cwd = confined_path(project_root, request['run_directory'])
    return lib, cwd


def execute_request(project_root: Path, fixture: str, leg: str, request: Mapping,
                    *, run: bool = False) -> dict:
    """Public CLI producer route; returns readiness, never scientific PASS.

    한국어: 세 경로 모두 동일한 비공기 범위를 적용한 후 각 생산자를 호출한다.
    """
    with preserved_process_context():
        return _execute_request(project_root, fixture, leg, request, run=run)


def _execute_request(project_root: Path, fixture: str, leg: str, request: Mapping,
                     *, run: bool = False) -> dict:
    """Execute inside the caller's restoration boundary. / 복원 경계 안에서 실행."""
    import openmc
    import openmc.deplete
    from openmc.deplete.d1s_unified_driver import prepare_unified_driver, run_unified_driver
    from openmc.deplete.d1s import prepare_tallies, unified_source_readiness
    chain_file = _checked_data(request.get('chain'), 'chain')
    cross_sections = _checked_data(request.get('cross_sections'), 'cross sections index')
    # Source builders can contain old module-scope configuration. Restore the
    # explicit pinned request after builder import, before any kernel/library use.
    openmc.config['chain_file'], openmc.config['cross_sections'] = str(chain_file), str(cross_sections)
    build = build_fixture(project_root, fixture,
        data_paths={'chain_file': chain_file, 'cross_sections': cross_sections},
        reference_variant=request.get('reference_variant', 'SS'))
    openmc.config['chain_file'], openmc.config['cross_sections'] = str(chain_file), str(cross_sections)
    build.model.materials.cross_sections = str(cross_sections)
    chain = openmc.deplete.Chain.from_xml(chain_file)
    grid = request.get('energy_grid_eV', [])
    scope = expand_nonair_scope(build, chain, energy_grid_eV=grid)
    result = dict(status='PREPARED', scientific_verdict='VERIFY_PENDING', fixture=fixture, leg=leg,
        source_hashes=build.sources, activation_mothers=scope.activation_mothers,
        fission_mothers=scope.fission_mothers,
        domain_ids=[c.id for c in scope.activation_domains], roots=scope.roots,
        irradiation_s=build.irradiation_s, cooling_times_s=build.cooling_times_s,
        data_bindings=build.data_bindings,
        request_sha256=hashlib.sha256(json.dumps(request, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest())
    if scope.missing_chain_nuclides:
        raise NeedsSource(f'Nonair nuclides absent from chain: {scope.missing_chain_nuclides}')
    if leg == 'unified':
        history = _history_request(request, scope.roots, build.irradiation_s)
        # One runtime table has no region selector. Require explicit evidence
        # that its normalized histories are common before material summation.
        if len(scope.activation_domains) > 1 and not request.get('shared_history_scope_evidence'):
            raise NeedsSource('Multiple domains require common-history evidence or region-weighted transport support')
        build.model.settings.photon_transport = True
        build.model.settings.use_decay_photons = True
        table, frozen, doses = prepare_unified_driver(build.model, roots=scope.roots,
            history_request=history, cooling_times=build.cooling_times_s, chain_file=chain_file,
            energy_grid_eV=grid, a_min=request.get('a_min'),
            support_policy=request.get('support_policy', 'relative_complete_positive_v1'),
            relative_cutoff=request.get('relative_cutoff', 1.0e-15))
        result.update(basis_id=table.basis_id, history_mode=table.history.mode, tally_ids=[t.id for t in doses])
        readiness = unified_source_readiness(table)
        result['source_readiness'] = readiness
        if readiness['status'] not in {'READY', 'RESPONSE_READY'}:
            result['status'] = readiness['status']
            if readiness['status'] == 'COMPUTED_SOURCE_ZERO':
                result['modeled_source_contribution'] = {
                    'classification': 'C0', 'mean': 0.0,
                    'uncertainty_kind': 'deterministic zero source, no Monte Carlo samples',
                    'cooling_times_s': build.cooling_times_s,
                    'scope': 'validated source-generated contribution only',
                    'transport_executed': False}
            return result
        if run:
            lib, cwd = _runtime(request, project_root)
            norm = dict(request.get('normalization', {}))
            norm['transport_root_rates_per_source'] = _root_map(norm.pop('transport_roots', None), 'value') or {}
            result['run'] = run_unified_driver(build.model, table, frozen, doses, cwd=cwd, normalization=norm)
            result['status'] = result['run']['status']
    elif leg == 'baseline':
        # No precompute installed. Existing detector responses are retained;
        # emitter attribution is rebuilt from the expanded material scope.
        for tally in build.model.tallies:
            tally.filters = [f for f in tally.filters if type(f).__name__ not in
                             {'ParentNuclideFilter', 'ChainStepFilter', 'FissionParentFilter'}]
        build.model.settings.photon_transport = True
        build.model.settings.use_decay_photons = True
        result['emitters'] = prepare_tallies(build.model, chain_file=str(chain_file))
        if run:
            lib, cwd = _runtime(request, project_root)
            if lib.is_initialized:
                raise ValueError('Baseline requires a fresh no-precompute library session')
            with lib.TemporarySession(model=build.model, cwd=cwd):
                lib.run()
            result['status'] = 'TRANSPORT_FINISHED_REDUCTION_PENDING'
    elif leg == 'reference':
        manager, kwargs = reference_call(build, chain_file=str(chain_file),
            supplied_request=_reference_request(project_root, request.get('reference')))
        result['reference_operator_kwargs'] = kwargs['operator_kwargs']
        result['reference_micro_kwargs'] = kwargs['micro_kwargs']
        if run:
            lib, cwd = _runtime(request, project_root)
            from mpi4py import MPI
            cwd.mkdir(parents=True, exist_ok=True)
            MPI.COMM_WORLD.barrier()
            previous = Path.cwd()
            try:
                os.chdir(cwd)
                manager.run(**kwargs)
            finally:
                os.chdir(previous)
            result['status'] = 'REFERENCE_FINISHED_REDUCTION_PENDING'
    else:
        raise ValueError(f'Unknown leg {leg}')
    return result


def _json_output(value: object) -> object:
    """Copy outward evidence to JSON without changing frozen tuple-key bases.

    Tuple-keyed maps become {"key_records": [{"key": [...], "value": ...}]}.
    In source_zero_evidence.per_root the key order remains exactly
    [alpha_zai, reaction_mt, incident_bin]; no stringification or key merging.
    한국어: 고정 기저를 변경하지 않고 튜플 키를 순서 보존 레코드로 출력한다.
    """
    if isinstance(value, Mapping):
        if any(isinstance(key, tuple) for key in value):
            return {'key_records': [
                {'key': _json_output(key), 'value': _json_output(item)}
                for key, item in value.items()]}
        return {key: _json_output(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_output(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'tolist'):
        return _json_output(value.tolist())
    raise TypeError(f'Unsupported evidence value for JSON: {type(value).__name__}')


def main(argv: Sequence[str] | None = None) -> int:
    """Build by default; --run is the explicit runtime entry. / 기본값은 준비."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', required=True, type=Path)
    parser.add_argument('--fixture', required=True, choices=['B18','B19','B20','B21','B22','G1','G2','G3','G4','BenchmarkD'])
    parser.add_argument('--leg', required=True, choices=['unified', 'baseline', 'reference'])
    parser.add_argument('--request', required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args(argv)
    request_path = confined_path(args.project_root, args.request)
    try:
        request = json.loads(request_path.read_text(encoding='utf-8'))
        result = execute_request(args.project_root, args.fixture, args.leg, request, run=args.run)
    except (NeedsSource, FileNotFoundError, ImportError) as exc:
        result = dict(status='NEEDS_SOURCE', reason=str(exc), scientific_verdict='VERIFY_PENDING')
    except (ValueError, TypeError, KeyError) as exc:
        status = 'NEEDS_SOURCE' if 'NOT_READY' in str(exc) or 'NEEDS_SOURCE' in str(exc) else 'INVALID_REQUEST'
        result = dict(status=status, reason=str(exc), scientific_verdict='VERIFY_PENDING')
    payload = json.dumps(_json_output(result), indent=2, allow_nan=False)
    print(payload)
    # Durable output is explicit and confined; build-only creates no hidden files.
    if 'request' in locals() and request.get('output'):
        output = confined_path(args.project_root, request['output'])
        is_master = True
        if args.run:
            from mpi4py import MPI
            is_master = MPI.COMM_WORLD.rank == 0
        if is_master:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(payload+'\n', encoding='utf-8')
    return 0 if result['status'] in {'PREPARED', 'CAPTURED', 'NONMASTER', 'COMPUTED_SOURCE_ZERO'} else 2


if __name__ == '__main__':
    raise SystemExit(main())
