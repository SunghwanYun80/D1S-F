"""Live unified driver.

Developer: Sunghwan Yun
Institution: KAERI

한국어: 실제 배치 누적합 차분을 수집하고 고정 계수로 합산한다.
Scientific acceptance requires independent compiled-route verification.
"""
from __future__ import annotations

from ctypes import c_bool
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .d1s_unified_history import generate_predictive_history, HistoryInput
from .d1s_method_f_precompute import prepare_unified_tallies
from .d1s import (prepare_fission_dose_tallies, install_method_f_precompute_table,
                  freeze_unified_factors, freeze_unified_source_normalization,
                  UnifiedBatchScores, reduce_unified_batch_scores, unified_source_readiness)

# Frozen technical conservation tolerances, before unit or transport evaluation.
SUM_RTOL = 1.0e-12
SUM_ATOL = 1.0e-14

# Storage layout only: upper bound of one HDF5 chunk of the raw increment
# dataset [bytes]. It decides how bytes are grouped on disk, never a value.
RAW_CHUNK_BYTES = 4 * 1024 * 1024


class RawIncrementDataset:
    """Per-batch SUM increments of one tally in HDF5 [score/source].

    Storage only: each captured increment (the unchanged float64 difference
    values - previous) is written as one row of /tally_<id>/increments with
    shape (batches, bins, columns) and is not retained in memory. len() is
    the number of captured batches. Values are read back exactly as written.
    한국어: 배치별 증분을 HDF5 에 한 행씩 쓰고 메모리에 남기지 않는다. 값은 바꾸지 않는다.
    """

    def __init__(self, handle: object, path: Path, name: str, shape: tuple) -> None:
        bins, columns = (int(n) for n in shape)
        per_row = max(1, RAW_CHUNK_BYTES // (8 * max(columns, 1)))
        self._handle = handle
        self.path, self.name = Path(path), name
        self.bins, self.columns, self.count = bins, columns, 0
        self._dataset = handle.create_dataset(
            name, shape=(0, bins, columns), maxshape=(None, bins, columns), dtype='<f8',
            chunks=(1, max(1, min(bins, per_row)), max(columns, 1)))

    def append(self, increment: np.ndarray) -> None:
        """Write one batch row, float64 as is. / 한 배치 기록."""
        increment = np.asarray(increment)
        if increment.dtype != np.float64 or increment.shape != (self.bins, self.columns):
            raise ValueError('Raw increment row is not the float64 (bins, columns) snapshot shape')
        try:
            self._dataset.resize(self.count + 1, axis=0)
            self._dataset[self.count] = increment
            self._handle.flush()
        except Exception as exc:  # I/O errors become an acquisition failure on master
            raise ValueError(f'Raw increment storage failed: {exc}') from exc
        self.count += 1

    def __len__(self) -> int:
        return self.count

    def matrix(self, start: int, stop: int, column: int) -> np.ndarray:
        """(batches, stop-start) float64 copy of one detector/column. / 행렬 읽기."""
        import h5py
        with h5py.File(self.path, 'r') as handle:
            return np.ascontiguousarray(handle[self.name][:, start:stop, column])

    def reference(self) -> dict:
        """JSON-safe pointer to the stored rows. / 저장 위치."""
        return dict(storage='hdf5', path=str(self.path), dataset=self.name,
                    shape=[self.count, self.bins, self.columns], dtype='float64',
                    unit='score/source (OpenMC batch SUM difference)')


class RawIncrementStore:
    """Exclusive-create HDF5 file for RawIncrementDataset rows. / 원자료 파일.

    Never overwrites: an existing path is refused. close() returns an error
    string instead of raising, so a master-only I/O error cannot strand ranks.
    """

    def __init__(self, path: object) -> None:
        import h5py
        self.path = Path(path)
        try:
            self._handle = h5py.File(self.path, 'x')
        except Exception as exc:
            raise ValueError(f'Raw increment store cannot be created: {exc}') from exc
        self._handle.attrs['layout'] = '/tally_<id>/increments: (batches, bins, columns) float64'

    def tally(self, tid: int, shape: tuple) -> RawIncrementDataset:
        """Dataset for one tally. / 탈리별 자료."""
        try:
            return RawIncrementDataset(self._handle, self.path, f'/tally_{int(tid)}/increments', shape)
        except Exception as exc:
            raise ValueError(f'Raw increment dataset cannot be created: {exc}') from exc

    def close(self) -> str | None:
        """Flush and close; report, never raise. / 닫기."""
        try:
            self._handle.close()
        except Exception as exc:
            return f'Raw increment storage failed at close: {exc}'
        return None


def _increment_shape(scores: object) -> tuple:
    """(batches, bins, columns) of captured increments. / 증분 형상."""
    if isinstance(scores, RawIncrementDataset):
        return (scores.count, scores.bins, scores.columns)
    if not scores:
        raise ValueError('No captured increments for a CAPTURED tally')
    return (len(scores),) + tuple(np.shape(scores[0]))


def _increment_matrix(scores: object, start: int, stop: int, column: int) -> np.ndarray:
    """(batches, stop-start) float64 rows of one detector/column. / 검출기 열.

    Same elements as the former raw.reshape(b, -1, nkeys, c)[:, d, :, c]
    view: bin index = detector*nkeys + key (final FissionParentFilter axis).
    """
    if isinstance(scores, RawIncrementDataset):
        return scores.matrix(start, stop, column)
    return np.stack([np.asarray(row)[start:stop, column] for row in scores])


def _field_values(record: object) -> dict:
    """Dataclass fields by reference, in field order; no deep copy. / 얕은 사본."""
    return {item.name: getattr(record, item.name) for item in fields(record)}


@dataclass
class BatchAcquisition:
    """Copied normalized SUM deltas [score/source]. / 복사한 배치 자료."""
    basis_id: str
    status: str = "NEEDS_VERIFICATION"
    reason: str = ""
    tallies: dict = field(default_factory=dict)
    normalization: str = "OpenMC batch normalization already applied; no particle/batch division"
    sum_rtol: float = SUM_RTOL
    sum_atol: float = SUM_ATOL


def tally_binding(tally: object, keys: Sequence) -> dict:
    """Bind exported model order to runtime IDs/counts. / 출력 모델 순서 결합.

    lib has no five-key getter; model XML order is the declared key source.
    C++ XML/statepoint order fidelity remains an independent test obligation.
    """
    ordered = tuple(tuple(int(v) for v in k) for k in keys)
    filters = tuple(tally.filters)
    if not filters or type(filters[-1]).__name__ != 'FissionParentFilter':
        raise ValueError('Unified key filter must be the final filter')
    if tuple(tuple(int(v) for v in k) for k in filters[-1].bins) != ordered:
        raise ValueError('Exported key order differs from frozen factors')
    return dict(keys=ordered, filter_ids=tuple(f.id for f in filters),
                filter_bins=tuple(f.num_bins for f in filters),
                scores=tuple(tally.scores), key_source='exported model XML',
                filter_types=tuple(type(f).__name__ for f in filters))


def collect_unified_batches(lib: object, tally_ids: Sequence[int], *,
                            expected_keys: Mapping[int, dict], basis_id: str,
                            raw_store: object = None) -> BatchAcquisition:
    """Use real simulation_init/iter_batches/SUM/finalize.

    All ranks call this function. Only master copies reduced tally storage.
    Master acquisition errors are retained while all ranks finish the iterator,
    preventing a master-only exception from stranding workers in MPI.
    Storage: increments are float64 arrays; with raw_store (a new HDF5
    path) each batch is written there and not retained in memory.
    한국어: 비활성 배치는 건너뛰고 마지막 배치까지 수집한다.
    """
    result = BatchAcquisition(basis_id)
    if not basis_id or not tally_ids or set(tally_ids) != set(expected_keys):
        result.reason = 'Missing basis, tally IDs, or exact tally bindings'
        return result
    try:
        reduced = (lib.settings.reduce_tallies if hasattr(lib.settings, 'reduce_tallies')
                   else c_bool.in_dll(lib._dll, 'reduce_tallies').value)
    except (AttributeError, ValueError):
        result.reason = 'Cannot establish runtime reduce_tallies setting'
        return result
    if not reduced:
        result.status, result.reason = 'UNSUPPORTED', 'reduce_tallies=false: rank realizations unsupported'
        return result
    master = lib.master()
    previous, start, counts = {}, {}, {}
    summed, store = {}, None
    failure = None

    def snapshot(tid: int) -> tuple[np.ndarray, int]:
        """Copy SUM, never cleared VALUE. / SUM을 즉시 복사한다."""
        tally = lib.tallies[tid]
        binding = expected_keys[tid]
        runtime_filters = tuple(tally.filters)
        if (tuple(f.id for f in runtime_filters) != tuple(binding['filter_ids'])
                or tuple(f.n_bins for f in runtime_filters) != tuple(binding['filter_bins'])
                or tuple(tally.scores) != tuple(binding['scores'])):
            raise ValueError('Runtime tally filter/score layout differs from exported model')
        values = np.array(tally.results[:, :, 1], dtype=float, copy=True)
        bins = int(np.prod(binding['filter_bins']))
        if (values.ndim != 2 or values.shape[0] != bins or not np.isfinite(values).all()
                or values.shape[1] != len(tally.nuclides)*len(tally.scores)):
            raise ValueError('Missing/nonfinite/misaligned full-bin SUM snapshot')
        return values, int(tally.num_realizations)

    lib.simulation_init()
    try:
        if master:
            try:
                if raw_store is not None:
                    store = RawIncrementStore(raw_store)
                for tid in tally_ids:
                    values, count = snapshot(tid)
                    previous[tid], start[tid], counts[tid] = values, (values.copy(), count), count
                    # Rows added in batch order from +0.0: the order of the former
                    # np.asarray(scores).sum(axis=0), bit-equal (tested).
                    summed[tid] = np.zeros_like(values)
                    result.tallies[tid] = dict(binding=expected_keys[tid],
                        nuclides=tuple(lib.tallies[tid].nuclides), batch_ids=[],
                        realization_ids=[], scores=([] if store is None else store.tally(tid, values.shape)),
                        initial_sum=values,
                        initial_count=count, final_sum=None, final_count=None,
                        conservation=False)
            except (ValueError, KeyError, AttributeError, IndexError) as exc:
                failure = str(exc)
        for batch_index, _ in enumerate(lib.iter_batches(), 1):
            if not master or failure:
                continue
            try:
                snaps = {tid: snapshot(tid) for tid in tally_ids}
                increments = {snaps[tid][1]-counts[tid] for tid in tally_ids}
                if increments not in ({0}, {1}):
                    raise ValueError('UNSUPPORTED: realization reset, cross-tally mismatch, or increment >1')
                increment = next(iter(increments))
                for tid, (values, count) in snaps.items():
                    row = result.tallies[tid]
                    if increment:
                        delta = values-previous[tid]
                        row['scores'].append(delta)
                        summed[tid] += delta
                        row['batch_ids'].append(int(lib.current_batch()) if hasattr(lib, 'current_batch') else batch_index)
                        row['realization_ids'].append(count)
                    elif not np.array_equal(values, previous[tid]):
                        raise ValueError('SUM changed without a realization')
                    previous[tid], counts[tid] = values, count
            except (ValueError, KeyError, AttributeError, IndexError) as exc:
                failure = str(exc)
        if master and not failure:
            for tid in tally_ids:
                row = result.tallies[tid]
                final, count = snapshot(tid)
                captured = len(row['scores'])
                row.update(final_sum=final, final_count=count,
                           conservation=bool(np.allclose(summed[tid], final-start[tid][0],
                               rtol=SUM_RTOL, atol=SUM_ATOL) and captured == count-start[tid][1]))
                if not row['conservation']:
                    failure = 'Cumulative SUM/count conservation failed'
            result.status = 'CAPTURED' if not failure else 'NEEDS_VERIFICATION'
    finally:
        if store is not None:
            closed = store.close()
            failure = failure or closed
        lib.simulation_finalize()
    if not master:
        result.status, result.reason = 'NONMASTER', 'Reduced realization copies reside on master'
    elif failure:
        result.status = 'UNSUPPORTED' if failure.startswith('UNSUPPORTED:') else 'NEEDS_VERIFICATION'
        result.reason = failure
    elif not any(row['scores'] for row in result.tallies.values()):
        result.status, result.reason = 'NEEDS_REALIZATIONS', 'No active realizations acquired'
    else:
        result.reason = 'Copied SUM differences conserve cumulative SUM and realization counts'
    return result


def prepare_unified_driver(model: object, *, roots: Sequence, history_request: Mapping,
                           cooling_times: Sequence[float], chain_file: object,
                           energy_grid_eV: Sequence[float] | None = None,
                           a_min: float | None = None,
                           support_policy: str = "relative_complete_positive_v1",
                           relative_cutoff: float = 1.0e-15) -> tuple:
    """Actual predictive-first producer route. / 실제 예측 경로."""
    mode = history_request.get('mode', 'predictive')
    data = dict(history_request)
    data.pop('mode', None)
    if mode == 'predictive':
        history = generate_predictive_history(roots=roots, **data)
    elif mode in {'reference_supplied', 'constant_regression'}:
        history = HistoryInput(mode=mode, **data)
    else:
        raise ValueError('Unknown explicit history mode')
    history.shapes(roots)  # Missing input cannot select legacy/constant fallback.
    options = {'support_policy': support_policy, 'relative_cutoff': relative_cutoff}
    if a_min is not None:
        options['a_min'] = a_min
    table = prepare_unified_tallies(model, roots=roots, history=history,
        cooling_times=cooling_times, energy_grid_eV=energy_grid_eV,
        chain_file=chain_file, **options)
    # Empty transport support is not a zero-source predicate. The reduction validates
    # the real precompute basis and producer evidence before selecting this boundary.
    if unified_source_readiness(table)['status'] not in {'READY', 'RESPONSE_READY'}:
        return table, (), ()
    frozen = tuple(freeze_unified_factors(table, i) for i in range(len(cooling_times)))
    import openmc
    doses = []
    # Preserve detector filters and scores; replace only the legacy attribution axes.
    for original in tuple(model.tallies):
        if not any(isinstance(f, openmc.EnergyFunctionFilter) for f in original.filters):
            continue
        filters = [f for f in original.filters if type(f).__name__ not in
                   {'ParentNuclideFilter', 'ChainStepFilter', 'FissionParentFilter'}]
        tally, model.tallies = prepare_fission_dose_tallies(table, dose_filters=filters,
            tallies=model.tallies, name=original.name+'_unified', scores=original.scores,
            estimator=original.estimator, model=model)
        model.tallies.remove(original)
        doses.append(tally)
    if not doses:
        raise ValueError('NEEDS_SOURCE: no original detector dose-response tally')
    return table, frozen, tuple(doses)


def run_unified_driver(model: object, table: object, frozen: Sequence,
                       doses: Sequence, *, cwd: Path, normalization: Mapping,
                       session_kwargs: Mapping | None = None,
                       evidence_context=None, raw_store: object = None) -> dict:
    """Install after library init, collect live data, then reduce.

    한국어: 절대 척도를 한 번만 적용하고 모든 공간/점수 열을 보존한다.
    Caller owns runtime authorization and must supply a project-local cwd.
    Storage: raw_store (a new HDF5 path) receives every per-batch
    increment; returned records hold references, not deep copies.
    """
    import openmc.lib as lib
    if lib.is_initialized:
        raise RuntimeError('A fresh library session is required for the bound model')
    if model.settings.run_mode == 'fixed source':
        sources = model.settings.source
        if sources is None or sum(float(source.strength) for source in sources) != 1.0:
            raise ValueError('UNSUPPORTED: fixed-source accumulated strength must equal one before terminal scaling')
    scale = freeze_unified_source_normalization(
        table, **normalization, evidence_context=evidence_context)
    bindings = {t.id: tally_binding(t, frozen[0].keys) for t in doses}
    with lib.TemporarySession(model=model, cwd=cwd, **dict(session_kwargs or {})):
        install_method_f_precompute_table(table, evidence_context=evidence_context)
        acquisition = collect_unified_batches(lib, tuple(bindings), expected_keys=bindings,
                                               basis_id=table.basis_id, raw_store=raw_store)
    output = {'acquisition': _field_values(acquisition), 'reductions': [], 'status': acquisition.status,
              'normalization': asdict(scale), 'qualification_scope': scale.qualification_scope,
              'unresolved_rate_inventory_roots': [root for root, _ in scale.response_null_roots]}
    if acquisition.status != 'CAPTURED':
        return output
    # Unit external strength was checked before transport; apply scale only here.
    for tid, row in acquisition.tallies.items():
        nkeys = len(frozen[0].keys)
        _, bins, columns = _increment_shape(row['scores'])
        if bins % nkeys:
            raise ValueError('Captured bins are not a whole number of frozen key blocks')
        for detector in range(bins // nkeys):
            for column in range(columns):
                batch = UnifiedBatchScores(frozen[0].keys, table.basis_id, _increment_matrix(
                    row['scores'], detector*nkeys, (detector+1)*nkeys, column))
                for cooling, factors in enumerate(frozen):
                    reduced = reduce_unified_batch_scores(batch, factors, scale)
                    output['reductions'].append(dict(tally_id=tid, detector_bin=detector,
                        score_column=column, cooling_index=cooling, result=_field_values(reduced)))
    return output
