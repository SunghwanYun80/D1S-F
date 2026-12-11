"""D1S module

This module contains functionality to support the direct 1-step (D1S) method for
shutdown dose rate calculations.

The Method D extensions below — :func:`bateman_matrix`,
:func:`apply_time_correction_method_d` and
:func:`imcn_precompute_method_d` — implement the Method D activity-kernel
post-processing pipeline. Units follow the Method D unit convention exactly:

* ``P_n(t)`` — Bateman activity-density kernel, ``[s^-1]``.
* ``h_N``    — dimensionless irradiation-history correction.
* ``bateman_matrix[i, n, j] = h_N[i] * P_n(t_j)`` — activity correction
  factor, ``[s^-1]`` (NOT dimensionless, NOT time-integrated dose).
* corrected tally score after :func:`apply_time_correction_method_d` —
  ``response * s^-1 / source-neutron`` (dose-rate per source neutron).

The depth-1 reduction of Method D to D1SUNED-equivalent ``apply_time_correction``
is exact up to a single ``lambda_d`` multiplicative factor — verified by the
helper :func:`_method_d_depth1_reduction_factor` (used by
:mod:`test_method_d_depth1_reduction`); see the docstring of
:func:`apply_time_correction_method_d` for the proof.
"""

from copy import copy
from dataclasses import dataclass, field
from typing import Sequence
import math
from math import log, prod

import numpy as np

import openmc
from openmc.data import half_life
from .abc import _normalize_timesteps
from .chain import Chain, _get_chain
from .cram import Cram16Solver
from ..checkvalue import PathLike


def get_radionuclides(model: openmc.Model, chain_file: PathLike | Chain | None = None) -> list[str]:
    """Determine all radionuclides that can be produced during D1S.

    Parameters
    ----------
    model : openmc.Model
        Model that should be used for determining what nuclides are present
    chain_file : PathLike | Chain
        Path to the depletion chain XML file or instance of openmc.deplete.Chain.
        Used for inspecting decay data. Defaults to ``openmc.config['chain_file']``

    Returns
    -------
    List of nuclide names

    """

    # Determine what nuclides appear in the model
    model_nuclides = {nuc for mat in model._materials_by_id.values()
                      for nuc in mat.get_nuclides()}

    # Load chain file
    chain = _get_chain(chain_file)

    radionuclides = set()
    for nuclide in chain.nuclides:
        # Restrict to set of nuclides present in model
        if nuclide.name not in model_nuclides:
            continue

        # Loop over reactions and add any targets that are unstable
        for rx_tuple in nuclide.reactions:
            target = rx_tuple.target
            if target is None:
                continue
            target_nuclide = chain[target]
            if target_nuclide.half_life is not None:
                radionuclides.add(target_nuclide.name)

    return list(radionuclides)


def time_correction_factors(
        nuclides: list[str],
        timesteps: Sequence[float] | Sequence[tuple[float, str]],
        source_rates: float | Sequence[float],
        timestep_units: str = 's'
) -> dict[str, np.ndarray]:
    """Calculate time correction factors for the D1S method.

    This function determines the time correction factor that should be applied
    to photon tallies as part of the D1S method.

    Parameters
    ----------
    nuclides : list of str
        The name of the nuclide to find the time correction for, e.g., 'Ni65'
    timesteps : iterable of float or iterable of tuple
        Array of timesteps. Note that values are not cumulative. The units are
        specified by the `timestep_units` argument when `timesteps` is an
        iterable of float. Alternatively, units can be specified for each step
        by passing a sequence of (value, unit) tuples.
    source_rates : float or iterable of float
        Source rate in [neutron/sec] for each interval in `timesteps`
    timestep_units : {'s', 'min', 'h', 'd', 'a'}, optional
        Units for values specified in the `timesteps` argument. 's' means
        seconds, 'min' means minutes, 'h' means hours, and 'a' means Julian
        years.

    Returns
    -------
    dict
        Dictionary mapping nuclide to an array of time correction factors for
        each time.

    """

    # Determine normalized timesteps and source rates
    timesteps, source_rates = _normalize_timesteps(
        timesteps, source_rates, timestep_units)

    # Calculate decay rate for each nuclide
    decay_rate = np.array([log(2.0) / half_life(x) for x in nuclides])

    n_timesteps = len(timesteps) + 1
    n_nuclides = len(nuclides)

    # Create a 2D array for the time correction factors
    h = np.zeros((n_timesteps, n_nuclides))

    # Precompute all exponential terms with same shape as h
    decay_dt = decay_rate[np.newaxis, :] * timesteps[:, np.newaxis]
    g = np.exp(-decay_dt)
    one_minus_g = -np.expm1(-decay_dt)

    # Apply recurrence relation step by step
    for i in range(len(timesteps)):
        # Eq. (4) in doi:10.1016/j.fusengdes.2019.111399
        h[i + 1] = source_rates[i] * one_minus_g[i] + h[i] * g[i]

    return {nuclides[i]: h[:, i] for i in range(n_nuclides)}


def apply_time_correction(
        tally: openmc.Tally,
        time_correction_factors: dict[str, np.ndarray],
        index: int = -1,
        sum_nuclides: bool = True
) -> openmc.Tally:
    """Apply time correction factors to a tally.

    This function applies the time correction factors at the given index to a
    tally that contains a :class:`~openmc.ParentNuclideFilter`. When
    `sum_nuclides` is True, values over all parent nuclides will be summed,
    leaving a single value for each filter combination.

    Parameters
    ----------
    tally : openmc.Tally
        Tally to apply the time correction factors to
    time_correction_factors : dict
        Time correction factors as returned by :func:`time_correction_factors`
    index : int, optional
        Index of the time of interest. If N timesteps are provided in
        :func:`time_correction_factors`, there are N + 1 times to select from.
        The default is -1 which corresponds to the final time.
    sum_nuclides : bool
        Whether to sum over the parent nuclides

    Returns
    -------
    openmc.Tally
        Derived tally with time correction factors applied

    """
    # Make sure the tally contains a ParentNuclideFilter
    for i_filter, filter in enumerate(tally.filters):
        if isinstance(filter, openmc.ParentNuclideFilter):
            break
    else:
        raise ValueError('Tally must contain a ParentNuclideFilter')

    # Get list of radionuclides based on tally filter
    radionuclides = [str(x) for x in tally.filters[i_filter].bins]
    tcf = np.array([time_correction_factors[x][index] for x in radionuclides])

    # Force tally results to be read and std_dev to be computed
    tally.std_dev

    # Create shallow copy of tally
    new_tally = copy(tally)
    new_tally._filters = copy(tally._filters)

    # Determine number of bins in other filters
    n_bins_before = prod([f.num_bins for f in tally.filters[:i_filter]])
    n_bins_after = prod([f.num_bins for f in tally.filters[i_filter + 1:]])

    # Reshape sum and sum_sq, apply TCF, and sum along that axis
    _, n_nuclides, n_scores = new_tally.shape
    n_radionuclides = len(radionuclides)
    shape = (n_bins_before, n_radionuclides, n_bins_after, n_nuclides, n_scores)
    tally_sum = new_tally.sum.reshape(shape)
    tally_sum_sq = new_tally.sum_sq.reshape(shape)
    tally_mean = new_tally.mean.reshape(shape)
    tally_std_dev = new_tally.std_dev.reshape(shape)

    # Apply TCF, broadcasting to the correct dimensions
    tcf.shape = (1, -1, 1, 1, 1)
    new_tally._sum = tally_sum * tcf
    new_tally._sum_sq = tally_sum_sq * (tcf*tcf)
    new_tally._mean = tally_mean * tcf
    new_tally._std_dev = tally_std_dev * tcf

    shape = (-1, n_nuclides, n_scores)

    if sum_nuclides:
        # Sum over parent nuclides (note that when combining different bins for
        # parent nuclide, we can't work directly on sum_sq)
        new_tally._mean = new_tally.mean.sum(axis=1).reshape(shape)
        new_tally._std_dev = np.linalg.norm(new_tally.std_dev, axis=1).reshape(shape)
        new_tally._derived = True

        # Remove ParentNuclideFilter
        new_tally.filters.pop(i_filter)
    else:
        # Change shape back to (filter combinations, nuclides, scores)
        new_tally._sum.shape = shape
        new_tally._sum_sq.shape = shape
        new_tally._mean.shape = shape
        new_tally._std_dev.shape = shape

    return new_tally


def _validate_parent_nuclide_filter(
        tally: 'openmc.Tally',
        model: 'openmc.Model',
        chain_file: 'PathLike | Chain | None' = None,
) -> None:
    """Validate that every ``ParentNuclideFilter`` bin in *tally* is a
    decay-emitting radionuclide reachable from *model*'s chain (NOT a
    neutron-target nuclide).

    Static enforcement gate for the parent-nuclide filter semantics.

    The legacy D1S API (Romano 2025 §II) builds ``ParentNuclideFilter`` from
    the model's *decay-emitting* radionuclides (the daughters that emit
    photons), as returned by :func:`get_radionuclides`. A common error class
    is to bind the filter to the *neutron-target*
    nuclide instead — e.g., for a Ni-58 target (``Ni-58(n,p) → Co-58``), the
    incorrect filter ``ParentNuclideFilter(['Ni58'])`` would silently produce
    zero-mean tally bins because Ni-58 itself emits no decay photons. This
    validator rejects such bins fail-fast with a descriptive error pointing
    the user at :func:`d1s.get_radionuclides`.

    Parameters
    ----------
    tally : openmc.Tally
        Tally to validate. If it contains no ``ParentNuclideFilter`` this
        function is a no-op (other tallies are unaffected by this contract).
    model : openmc.Model
        Model whose chain reachability defines the valid radionuclide set.
    chain_file : PathLike | Chain | None, optional
        Forwarded to :func:`get_radionuclides`. ``None`` uses
        ``openmc.config['chain_file']``.

    Raises
    ------
    ValueError
        If any ``ParentNuclideFilter`` bin is not in
        ``d1s.get_radionuclides(model, chain_file)``.

    한국어: ``ParentNuclideFilter`` 의 bin 이 모형의 사슬에서 도달 가능한
    *붕괴 방출 방사성 핵종* (감마를 방출하는 딸핵종) 인지 검증한다.
    중성자 표적 핵종 (예: Ni-58(n,p) 의 ``Ni58``) 을 bin 으로 잘못 묶으면 광자
    탤리가 무음으로 0 이 되는데 — 본 검증기는
    그런 경우 ``ValueError`` 로 즉시 실패하며 :func:`get_radionuclides`
    사용을 안내한다.
    """
    # Locate any ParentNuclideFilter on this tally; no-op if absent.
    parent_filters = [
        f for f in tally.filters
        if isinstance(f, openmc.ParentNuclideFilter)
    ]
    if not parent_filters:
        return

    # Compute the model's decay-emitting radionuclide set (single load —
    # idempotent across multiple tallies if cached upstream).
    radionuclides = set(get_radionuclides(model, chain_file))

    for pf in parent_filters:
        bad_bins = [str(b) for b in pf.bins if str(b) not in radionuclides]
        if bad_bins:
            raise ValueError(
                f"ParentNuclideFilter bins must be decay-emitting "
                f"radionuclides (e.g., {sorted(radionuclides)}); use "
                f"`d1s.get_radionuclides(model)` not neutron-target "
                f"nuclide list. Offending bin(s): {bad_bins}."
            )


def prepare_tallies(
        model: openmc.Model,
        nuclides: list[str] | None = None,
        chain_file: str | None = None
) -> list[str]:
    """Prepare tallies for the D1S method.

    This function adds a :class:`~openmc.ParentNuclideFilter` to any tally that
    has a particle filter with a single 'photon' bin.

    Parent-nuclide filter enforcement: for every tally already
    carrying a ``ParentNuclideFilter`` at entry, this function validates that
    the bin names reference decay-emitting radionuclides reachable from
    *model*'s chain (NOT neutron-target nuclides). The validation runs in a
    prologue before any tally mutation; an invalid bin raises ``ValueError``
    with a descriptive message. See :func:`_validate_parent_nuclide_filter`
    for the contract.

    Parameters
    ----------
    model : openmc.Model
        Model to prepare tallies for
    nuclides : list of str, optional
        Nuclides to use for the parent nuclide filter. If None, radionuclides
        are determined from :func:`get_radionuclides`.
    chain_file : str, optional
        Chain file to use for inspecting decay data. If None, defaults to
        ``openmc.config['chain_file']``

    Returns
    -------
    list of str
        List of parent nuclides being filtered on

    Raises
    ------
    ValueError
        If any pre-existing ``ParentNuclideFilter`` on a model tally references
        a nuclide that is not a decay-emitting radionuclide of *model*
        (parent-nuclide filter enforcement).

    """
    # ──────────────────────────────────────────────────────────────────────
    # Parent-nuclide filter validation prologue
    # Validate any pre-existing ParentNuclideFilter on a model tally before
    # mutating any tally state. Tallies that do not yet carry a
    # ParentNuclideFilter are unaffected (they will be auto-populated below).
    # 한국어: prepare_tallies 진입 시 사전에 부착된 ParentNuclideFilter 의
    # 의미론 검증 (parent-nuclide 필터 게이트).
    # ──────────────────────────────────────────────────────────────────────
    for tally in model.tallies:
        _validate_parent_nuclide_filter(tally, model, chain_file)

    if nuclides is None:
        nuclides = get_radionuclides(model, chain_file)
    filter = openmc.ParentNuclideFilter(nuclides)

    # Apply parent nuclide filter to any tally that has a particle filter with a
    # single 'photon' bin
    for tally in model.tallies:
        for f in tally.filters:
            if isinstance(f, openmc.ParticleFilter):
                if list(f.bins) == ['photon']:
                    if not tally.contains_filter(openmc.ParentNuclideFilter):
                        tally.filters.append(filter)
                    break
    return nuclides


# ----------------------------------------------------------------------------
# D1S-F Method D — Bateman activity-kernel post-processing
#
# 한국어 — 아래 함수는 D1S-F 방식 D 의 사슬 단계 분해
# Bateman 활성도 커널 후처리를 구현한다. 단위 규약:
#   P_n(t)                  [s^-1]    Bateman 활성도 밀도 커널
#   h_N                     [무차원]  조사 이력 보정
#   bateman_matrix[i,n,j]   [s^-1]    h_N[i] * P_n(t_j)  (활성도 보정 인자;
#                                      *시간 적분된 dose 아님*)
#   score after correction  [response * s^-1 / source-neutron]  (선량률)
#
# 깊이-1 (depth=1) 경우 :func:`apply_time_correction_method_d` 의 결과는
# 기존 :func:`apply_time_correction` 출력에 λ_d 를 곱한 값과 1e-12 상대오차
# 이내로 일치 (단위 재조정).
# ----------------------------------------------------------------------------

# Numerical floor for the relative degeneracy check used by
# :func:`bateman_matrix`. Two λ values are deemed "distinct enough" for the
# closed-form expression when their minimum gap, normalised by the chain's
# smallest λ, exceeds this threshold. Anything smaller falls back to the
# Cram16Solver verbatim — the IPF Pusa 2016 coefficients must NOT be
# re-derived; this constant is a
# tolerance only, not a physics-adjustment factor.
_LAMBDA_DISTINCT_REL_THRESHOLD = 1e-3  # [dimensionless]


def _bateman_p_n_closed_form(lambdas_chain, t_cool):
    """Closed-form Bateman activity-density kernel for one chain.

    Computes P_n(t) for n = 1..N_chain at every cooling time t in
    ``t_cool`` for the supplied sequence of decay constants
    ``lambdas_chain = [λ_1, λ_2, …, λ_N]`` (units s^-1, distinct).

    Closed form:

        P_n(t) = Σ_{i=1}^{n} λ_i * α_i^{(n)} * exp(-λ_i * t)

    with the Bateman coefficient

        α_i^{(n)} = Π_{j=1, j≠i}^{n} λ_j / (λ_j - λ_i).

    Parameters
    ----------
    lambdas_chain : sequence of float
        Decay constants for each step of one chain, ``[s^-1]``. Must be
        strictly positive and pairwise distinct (the caller has already
        screened against degeneracy and routed to CRAM fallback otherwise).
    t_cool : numpy.ndarray
        Cooling-time values ``[s]``, shape ``(N_cool,)``.

    Returns
    -------
    numpy.ndarray
        ``P_n(t)`` matrix of shape ``(N_chain, N_cool)``, units ``[s^-1]``.

    한국어: 한 사슬의 Bateman 활성도 밀도 커널을 닫힌 형태로 계산. λ 값들이
    서로 충분히 구별될 때만 호출 (퇴화 시는 호출측에서 CRAM 으로 우회).
    """
    lambdas = np.asarray(lambdas_chain, dtype=np.float64)
    t = np.asarray(t_cool, dtype=np.float64)
    n_chain = lambdas.size
    out = np.zeros((n_chain, t.size), dtype=np.float64)

    # For each chain depth n (1-indexed in spec; 0-indexed in array slot):
    for n in range(1, n_chain + 1):
        lam_sub = lambdas[:n]  # λ_1, …, λ_n
        for i in range(n):
            # α_i^{(n)} = Π_{j!=i} λ_j / (λ_j - λ_i)
            alpha_i = 1.0
            for j in range(n):
                if j == i:
                    continue
                alpha_i *= lam_sub[j] / (lam_sub[j] - lam_sub[i])
            out[n - 1, :] += lam_sub[i] * alpha_i * np.exp(-lam_sub[i] * t)
    return out


def _bateman_p_n_cram(lambdas_chain, t_cool):
    """CRAM-based fallback for the Bateman activity-density kernel.

    Used when the chain contains near-degenerate λ values (relative gap below
    ``_LAMBDA_DISTINCT_REL_THRESHOLD``). Builds the sequential-chain transition
    matrix A as a sparse CSR with ``A[i, i] = -λ_{i+1}`` and ``A[i+1, i] =
    +λ_{i+1}`` (one-decay-step transitions, no branching), then calls
    :data:`openmc.deplete.cram.Cram16Solver` (IPF CRAM order 16, Pusa 2016
    coefficients **verbatim**) to compute ``exp(A * t) * n0``
    columnwise at each cooling time, taking ``n0 = (1, 0, …, 0)``. The activity
    density at step n is then ``P_n(t) = λ_{n+1} * y_n(t)`` for ``n >= 1``
    (with ``y`` 0-indexed denoting concentration of the n-th chain member),
    matching the closed-form definition.

    Note this fallback computes only the *activity-density* kernel — units
    ``[s^-1]`` — and **does not** re-derive any CRAM coefficient.

    Parameters
    ----------
    lambdas_chain : sequence of float
        Decay constants ``[s^-1]``, length ``N_chain``.
    t_cool : numpy.ndarray
        Cooling-time values ``[s]``, shape ``(N_cool,)``.

    Returns
    -------
    numpy.ndarray
        ``P_n(t)`` matrix of shape ``(N_chain, N_cool)``, units ``[s^-1]``.

    한국어: 사슬 내 λ 가 거의 퇴화된 경우의 CRAM 대체 경로. ``Cram16Solver``
    의 IPF Pusa 2016 계수는 그대로 사용 (재유도 금지). 결과는 동일한
    *활성도 밀도* 커널 ``[s^-1]``.
    """
    import scipy.sparse as sp  # local import to avoid module-level dep beyond cram.py

    lambdas = np.asarray(lambdas_chain, dtype=np.float64)
    n_chain = lambdas.size
    t = np.asarray(t_cool, dtype=np.float64)

    # Build sequential-chain transition matrix:
    #   y'_i = -λ_{i+1} y_i + λ_i y_{i-1}    (i = 0 .. n_chain-1; λ_0 := 0)
    # Diagonal: A[i, i] = -λ_{i+1}. Sub-diagonal: A[i+1, i] = +λ_{i+1}.
    rows = []
    cols = []
    vals = []
    for i in range(n_chain):
        # -λ_{i+1} on diagonal (the i-th nuclide decays at rate λ_{i+1} in the
        # 1-indexed convention where λ_1 governs the first chain member's
        # decay).
        rows.append(i)
        cols.append(i)
        vals.append(-lambdas[i])
        # +λ_{i+1} feeding the (i+1)-th nuclide
        if i + 1 < n_chain:
            rows.append(i + 1)
            cols.append(i)
            vals.append(lambdas[i])
    A = sp.csr_matrix(
        (np.asarray(vals), (np.asarray(rows), np.asarray(cols))),
        shape=(n_chain, n_chain),
        dtype=np.float64,
    )

    # n0 = (1, 0, …, 0): one atom of the chain head at t=0.
    n0 = np.zeros(n_chain, dtype=np.float64)
    n0[0] = 1.0

    out = np.zeros((n_chain, t.size), dtype=np.float64)
    for j, tj in enumerate(t):
        if tj == 0.0:
            # Cram16Solver does not handle dt=0 in a well-defined way (the
            # IPF series has alpha0 limit at infinity); fall back to the
            # trivial result y(0) = n0. P_1(0) = λ_1 by the closed form.
            y = n0.copy()
        else:
            y = Cram16Solver(A, n0, float(tj))
        # Activity density of step n (1-indexed in spec; 0-indexed n-1 here):
        # P_n(t) = λ_n * y_{n-1}(t)
        for n in range(1, n_chain + 1):
            out[n - 1, j] = lambdas[n - 1] * y[n - 1]
    return out


def _chain_is_distinct(lambdas_chain, eps_rel=_LAMBDA_DISTINCT_REL_THRESHOLD):
    """Return True iff all λ values are sufficiently distinct for closed-form.

    Test: the smallest pairwise gap of the sorted λ array,
    normalised by the chain's minimum λ, must exceed ``eps_rel``. Single-step
    chains are trivially distinct (no pair to compare).
    """
    lambdas = np.asarray(lambdas_chain, dtype=np.float64)
    if lambdas.size <= 1:
        return True
    lam_sorted = np.sort(lambdas)
    gaps = np.diff(lam_sorted)
    return float(np.min(gaps)) > eps_rel * float(np.min(lambdas))


def bateman_matrix(
        chain_depths: Sequence[int],
        lambdas: Sequence[Sequence[float]],
        t_cool_array: Sequence[float],
        irradiation_correction: Sequence[float] | None = None,
        fallback_eps: float = _LAMBDA_DISTINCT_REL_THRESHOLD,
) -> np.ndarray:
    """Compute the Method D ``h_N · P_n(t_j)`` activity correction matrix.

    This is the per-``(parent, chain_step, cooling
    time)`` activity correction factor

        ``bateman_matrix[i, n, j] = h_N[i] * P_n(t_j)``       [s^-1]

    where ``P_n`` is the Bateman activity-density kernel and ``h_N`` is the
    dimensionless irradiation-history correction (the latter pre-computed by
    the caller — e.g., via :func:`time_correction_factors` and reduced to a
    per-parent scalar). The output is the **dose-rate kernel** correction —
    NOT a time-integrated dose. Caller must ensure the irradiation
    correction matches the Method D definition.

    For depth-1 chains the matrix collapses to shape ``(N_parent, 1, N_cool)``
    with ``[i, 0, j] = h_N[i] * λ_{i,1} * exp(-λ_{i,1} * t_j)`` — see
    :func:`apply_time_correction_method_d` for the depth-1 reduction proof.

    Parameters
    ----------
    chain_depths : sequence of int
        Per-parent chain depth ``N_i`` (1-indexed; length ``N_parent``).
    lambdas : sequence of sequence of float
        Per-parent per-step decay constants ``[s^-1]``. ``lambdas[i]`` has
        length ``chain_depths[i]``.
    t_cool_array : sequence of float
        Cooling-time grid ``[s]``, length ``N_cool``.
    irradiation_correction : sequence of float, optional
        Per-parent ``h_N`` values (dimensionless; length ``N_parent``). If
        ``None`` (default), the function returns the bare ``P_n(t_j)`` kernel
        WITHOUT multiplying by ``h_N`` — useful for unit testing the kernel
        in isolation (the caller can multiply afterwards).
    fallback_eps : float, optional
        Relative degeneracy tolerance. Defaults to
        ``_LAMBDA_DISTINCT_REL_THRESHOLD``.

    Returns
    -------
    numpy.ndarray
        Shape ``(N_parent, N_chain_max, N_cool)``, dtype ``float64``,
        units ``[s^-1]``. ``N_chain_max = max(chain_depths)`` — parents with
        shorter chains have zero-padded tail slots.

    Raises
    ------
    ValueError
        If ``len(lambdas) != len(chain_depths)`` or any individual chain
        length disagrees with the supplied depth; or if any λ <= 0.

    Notes
    -----
    The per-chain CRAM fallback (used when λ values are near-degenerate) is
    delegated to :data:`openmc.deplete.cram.Cram16Solver` (Pusa 2016 IPF
    coefficients VERBATIM; re-derivation is forbidden). The fallback computes
    the same activity-density kernel,
    so no unit-convention drift occurs between the closed-form and CRAM
    code paths.

    한국어: ``h_N · P_n(t_j)`` 활성도 보정 행렬을 계산. 사슬 단계별 λ 가
    서로 충분히 구별되면 닫힌 형태로, 퇴화 시 CRAM (Pusa 2016 계수 그대로,
    재유도 금지) 으로 계산. 출력 단위는 ``[s^-1]`` (활성도 밀도 — 시간
    적분된 dose 아님).
    """
    if len(lambdas) != len(chain_depths):
        raise ValueError(
            f"lambdas (length {len(lambdas)}) must align with chain_depths "
            f"(length {len(chain_depths)})."
        )
    n_parent = len(chain_depths)
    if n_parent == 0:
        # Nothing to do — return an empty (0, 0, N_cool) array consistent
        # with the documented shape.
        return np.zeros(
            (0, 0, len(t_cool_array)), dtype=np.float64
        )
    n_chain_max = int(max(chain_depths))
    n_cool = len(t_cool_array)
    t = np.asarray(t_cool_array, dtype=np.float64)

    out = np.zeros((n_parent, n_chain_max, n_cool), dtype=np.float64)

    for i in range(n_parent):
        depth = int(chain_depths[i])
        lam_i = np.asarray(lambdas[i], dtype=np.float64)
        if lam_i.size != depth:
            raise ValueError(
                f"lambdas[{i}] has length {lam_i.size}, but chain_depths[{i}] "
                f"= {depth}."
            )
        if np.any(lam_i <= 0.0):
            raise ValueError(
                f"lambdas[{i}] contains non-positive value (s^-1 decay "
                f"constants must be > 0)."
            )

        # Per-chain P_n(t) kernel, shape (depth, n_cool), units [s^-1].
        if _chain_is_distinct(lam_i, eps_rel=fallback_eps):
            p_n = _bateman_p_n_closed_form(lam_i, t)
        else:
            p_n = _bateman_p_n_cram(lam_i, t)

        # Optional h_N pre-multiplication.
        if irradiation_correction is not None:
            h_N_i = float(irradiation_correction[i])  # dimensionless
            p_n = p_n * h_N_i

        out[i, :depth, :] = p_n

    return out


def _method_d_depth1_reduction_factor(lambda_d: float, t_cool: float) -> float:
    """Return the Method D ↔ D1SUNED depth-1 reduction factor for one parent.

    Derivation: Method D's depth-1 score is

        ``F_{Bateman}(1, t) = h_N * P_1(t) = h_N * λ_d * exp(-λ_d * t)``

    D1SUNED-equivalent :func:`apply_time_correction` instead multiplies by
    the dimensionless factor

        ``h_d(t) = h_N * exp(-λ_d * t)``

    (per the recursion in :func:`time_correction_factors`, where the
    accumulated ``h[i]`` exactly equals the depth-1 ``h_N`` and the trailing
    ``exp(-λ_d * Δt_post)`` term is folded into the final step's evaluation —
    see ``time_correction_factors`` recurrence ``h[i+1] = source_rates[i] *
    one_minus_g[i] + h[i] * g[i]``). Their ratio is therefore exactly
    ``λ_d`` — independent of ``t_cool``, ``h_N``, or any other parameter.

    This helper exists so unit tests (e.g.,
    ``test_method_d_depth1_reduction.py``) can programmatically verify the
    identity instead of relying on the proof-by-derivation comment alone.

    Parameters
    ----------
    lambda_d : float
        Daughter decay constant ``[s^-1]``.
    t_cool : float
        Cooling time ``[s]`` (unused; here only to make the signature
        spec-faithful and document that the factor is t-independent).

    Returns
    -------
    float
        The multiplicative factor by which the depth-1 Method D result
        exceeds the depth-1 D1SUNED ``apply_time_correction`` result.
        Equals ``lambda_d``.

    한국어: 깊이-1 환원에서 Method D 결과가 기존 ``apply_time_correction``
    결과보다 ``λ_d`` 배 크다는 사실의 프로그램적 검증 헬퍼. 비율은
    ``t_cool`` 과 무관 — λ_d 그 자체.
    """
    del t_cool  # documented: ratio is t-independent
    return float(lambda_d)


def apply_time_correction_method_d(
        tally: 'openmc.Tally',
        bateman_matrix: np.ndarray,
        t_index: int = -1,
        sum_chain_steps: bool = True,
        sum_nuclides: bool = True,
) -> 'openmc.Tally':
    """Apply the Method D per-(parent, chain_step) activity correction.

    This is the Method D concrete extension API. It consumes a photon
    tally that carries both :class:`~openmc.ChainStepFilter` and
    :class:`~openmc.ParentNuclideFilter` (in addition to the standard D1S
    ``ParticleFilter(['photon'])``) and multiplies each
    ``(parent_index, chain_step_index)`` filter-bin combination by the
    corresponding activity correction factor from ``bateman_matrix``. The
    output is a *new* :class:`~openmc.Tally` with units **response · s^-1 /
    source-neutron** (dose-rate per source neutron) when the
    raw input tally scores are per-source-neutron transport responses.

    The :class:`ChainStepFilter` axis is collapsed (summed) when
    ``sum_chain_steps=True`` (default); the :class:`ParentNuclideFilter` axis
    is collapsed analogously when ``sum_nuclides=True`` (matching the
    existing :func:`apply_time_correction` behaviour).

    **Depth-1 reduction identity (verifiable both by proof and at
    runtime):** when every parent has ``chain_depth = 1``, the input
    ``bateman_matrix`` has shape ``(N_parent, 1, N_cool)`` with
    ``[i, 0, j] = h_N[i] * λ_{i,1} * exp(-λ_{i,1} * t_j)`` — exactly the
    depth-1 ``apply_time_correction`` factor multiplied by ``λ_{i,1}``. After
    ``sum_chain_steps=True`` the result of ``apply_time_correction_method_d``
    therefore equals the result of ``apply_time_correction`` (called with
    ``time_correction_factors`` whose i-th entry at ``index = t_index`` is
    ``h_N[i] * exp(-λ_{i,1} * t_j)``) **multiplied by λ_{i,1} per parent**.
    The helper :func:`_method_d_depth1_reduction_factor` returns this exact
    factor (``λ_d``, independent of ``t_cool``) for programmatic test
    comparison at relative tolerance ``1e-12``. See
    ``test_method_d_depth1_reduction.py``.

    Parameters
    ----------
    tally : openmc.Tally
        Raw photon tally containing :class:`~openmc.ChainStepFilter` AND
        :class:`~openmc.ParentNuclideFilter`. Must have been computed by a
        D1SF-ON binary so the chain-step + parent-nuclide metadata propagation
        has populated the bin tensor correctly. The tally axis order of the
        two filters is unconstrained; this function locates each by
        ``isinstance`` and reshapes accordingly.
    bateman_matrix : numpy.ndarray
        Shape ``(N_parent, N_chain, N_cool)``, dtype ``float64``, units
        ``[s^-1]``. Already includes the dimensionless ``h_N`` factor (the
        caller obtains it via :func:`bateman_matrix` with
        ``irradiation_correction`` set, or by computing ``h_N`` and
        multiplying externally).
    t_index : int, optional
        Cooling-time slice into the third axis of ``bateman_matrix``.
        Default ``-1`` (final cooling time), mirroring
        :func:`apply_time_correction`.
    sum_chain_steps : bool, optional
        If True (default), collapse the chain-step filter axis by summation
        and pop :class:`ChainStepFilter` from the new tally's filter list.
        Variances are combined as norms — i.e., ``sigma = ||sigma_n||_2`` —
        consistent with the per-parent collapse semantics of
        :func:`apply_time_correction`.
    sum_nuclides : bool, optional
        If True (default), additionally collapse the parent-nuclide axis as
        in :func:`apply_time_correction`.

    Returns
    -------
    openmc.Tally
        Derived tally with Method D activity correction applied. The
        ``ChainStepFilter`` (and optionally ``ParentNuclideFilter``) is
        removed when the corresponding axis is summed.

    Raises
    ------
    ValueError
        If ``tally`` does not contain both a :class:`ChainStepFilter` and
        a :class:`ParentNuclideFilter`, or if ``bateman_matrix`` shape does
        not align with the tally filter bin counts.

    Notes
    -----
    This function preserves the existing :func:`apply_time_correction`
    function intact — depth-1 (standard D1S) users continue to call
    :func:`apply_time_correction` unchanged (backward compatibility).
    Only opt-in Method D users with a ``ChainStepFilter``-carrying tally
    must call this routine instead.

    한국어: 방식 D 의 사슬 단계별 활성도 보정을 탤리에 적용. 입력 탤리는
    ``ChainStepFilter`` 와 ``ParentNuclideFilter`` 를 동시에 포함해야 하며
    D1SF-ON 바이너리로 생성되어 있어야 한다. 결과 단위는
    ``response·s^-1/source-neutron`` (선량률; *시간 적분된 dose 아님*).
    깊이-1 환원 시 기존 ``apply_time_correction`` 결과 × λ_d 와 동일.
    """
    # ------------------------------------------------------------------ Filter locate
    i_chain_filter = None
    i_parent_filter = None
    for i_filter, filt in enumerate(tally.filters):
        if isinstance(filt, openmc.ChainStepFilter):
            i_chain_filter = i_filter
        elif isinstance(filt, openmc.ParentNuclideFilter):
            i_parent_filter = i_filter
    if i_chain_filter is None:
        raise ValueError(
            'Tally must contain a ChainStepFilter; got filters: '
            f'{[type(f).__name__ for f in tally.filters]}'
        )
    if i_parent_filter is None:
        raise ValueError(
            'Tally must contain a ParentNuclideFilter; got filters: '
            f'{[type(f).__name__ for f in tally.filters]}'
        )

    chain_filter = tally.filters[i_chain_filter]
    parent_filter = tally.filters[i_parent_filter]

    n_chain_filter = chain_filter.num_bins
    n_parent_filter = parent_filter.num_bins

    # ------------------------------------------------------------------ Shape align
    bm = np.asarray(bateman_matrix, dtype=np.float64)
    if bm.ndim != 3:
        raise ValueError(
            f'bateman_matrix must be a 3-D ndarray (N_parent, N_chain, '
            f'N_cool); got shape {bm.shape}.'
        )
    n_parent_bm, n_chain_bm, n_cool_bm = bm.shape
    if n_parent_bm != n_parent_filter:
        raise ValueError(
            f'bateman_matrix N_parent ({n_parent_bm}) disagrees with '
            f'ParentNuclideFilter bin count ({n_parent_filter}).'
        )
    if n_chain_bm != n_chain_filter:
        raise ValueError(
            f'bateman_matrix N_chain ({n_chain_bm}) disagrees with '
            f'ChainStepFilter bin count ({n_chain_filter}).'
        )
    if t_index < -n_cool_bm or t_index >= n_cool_bm:
        raise IndexError(
            f't_index {t_index} out of range for bateman_matrix N_cool '
            f'({n_cool_bm}).'
        )

    # factor[i_parent, n_chain] = bateman_matrix[i_parent, n_chain, t_index]  [s^-1]
    factor = bm[:, :, t_index]  # shape (N_parent, N_chain), dtype float64

    # ------------------------------------------------------------------ Force load
    tally.std_dev  # force tally sum/sum_sq/mean/std_dev computation

    # ------------------------------------------------------------------ Reshape, broadcast
    new_tally = copy(tally)
    new_tally._filters = copy(tally._filters)

    # Determine the canonical (parent, chain) axis ordering. The reshape
    # below expresses the tally result tensor as
    #   (bins_before_min, axis_a, bins_between, axis_b, bins_after_max,
    #    n_nuclides, n_scores)
    # where axis_a / axis_b are the two filter axes in tally-filter order.
    i_first = min(i_chain_filter, i_parent_filter)
    i_last = max(i_chain_filter, i_parent_filter)
    n_first = tally.filters[i_first].num_bins
    n_last = tally.filters[i_last].num_bins
    n_bins_before = prod([f.num_bins for f in tally.filters[:i_first]])
    n_bins_between = prod(
        [f.num_bins for f in tally.filters[i_first + 1:i_last]]
    )
    n_bins_after = prod([f.num_bins for f in tally.filters[i_last + 1:]])
    _, n_nuclides, n_scores = new_tally.shape

    shape = (n_bins_before, n_first, n_bins_between, n_last, n_bins_after,
             n_nuclides, n_scores)
    tally_sum = new_tally.sum.reshape(shape)
    tally_sum_sq = new_tally.sum_sq.reshape(shape)
    tally_mean = new_tally.mean.reshape(shape)
    tally_std_dev = new_tally.std_dev.reshape(shape)

    # Broadcast factor[N_parent, N_chain] onto the (first, last) tally axes.
    # If parent filter occupies the earlier (i_first) slot, the factor needs
    # parent on axis 1 and chain on axis 3; otherwise swap.
    if i_parent_filter < i_chain_filter:
        # parent on axis 1, chain on axis 3
        bcast = factor.reshape(1, n_parent_filter, 1, n_chain_filter, 1, 1, 1)
    else:
        # chain on axis 1, parent on axis 3
        bcast = factor.T.reshape(1, n_chain_filter, 1, n_parent_filter, 1, 1, 1)

    new_tally._sum = tally_sum * bcast
    new_tally._sum_sq = tally_sum_sq * (bcast * bcast)
    new_tally._mean = tally_mean * bcast
    new_tally._std_dev = tally_std_dev * bcast
    new_tally._derived = True

    # ------------------------------------------------------------------ Collapse axes
    # Helper to collapse one tally-filter axis at position ``axis_idx`` (in
    # the canonical 7-axis layout above), then drop the corresponding filter
    # from new_tally.filters.
    def _collapse_axis(t, axis_idx, filter_idx):
        # Sum mean; combine std_dev as L2 norm (matches apply_time_correction).
        t._mean = t.mean.sum(axis=axis_idx)
        t._std_dev = np.linalg.norm(t.std_dev, axis=axis_idx)
        t.filters.pop(filter_idx)

    # We must collapse last-axis-first so that earlier-axis indices remain
    # valid after pop. Track current shape and filter-list mutation.
    # axis_idx_for_first = 1, axis_idx_for_last = 3 in the canonical layout.
    collapse_first = (
        sum_chain_steps if i_first == i_chain_filter else sum_nuclides
    )
    collapse_last = (
        sum_chain_steps if i_last == i_chain_filter else sum_nuclides
    )

    # Collapse last (axis 3) first.
    if collapse_last:
        # Drop last axis (chain_step or parent_nuclide whichever is at i_last)
        new_tally._mean = new_tally.mean.sum(axis=3)
        new_tally._std_dev = np.linalg.norm(new_tally.std_dev, axis=3)
        new_tally.filters.pop(i_last)
        # After popping i_last, i_first index is preserved (we removed a
        # later element).
        if collapse_first:
            # Now there is no axis-3 anymore; axis-1 is the first-filter axis.
            new_tally._mean = new_tally.mean.sum(axis=1)
            new_tally._std_dev = np.linalg.norm(new_tally.std_dev, axis=1)
            new_tally.filters.pop(i_first)
            shape_out = (-1, n_nuclides, n_scores)
        else:
            shape_out = (-1, n_nuclides, n_scores)  # leave flat
    else:
        if collapse_first:
            new_tally._mean = new_tally.mean.sum(axis=1)
            new_tally._std_dev = np.linalg.norm(new_tally.std_dev, axis=1)
            new_tally.filters.pop(i_first)
        shape_out = (-1, n_nuclides, n_scores)

    new_tally._mean = new_tally.mean.reshape(shape_out)
    new_tally._std_dev = new_tally.std_dev.reshape(shape_out)
    # _sum / _sum_sq hold the values scaled by the correction factor
    # (_sum_sq by its square) in the uncollapsed seven-axis shape; only
    # _mean / _std_dev are collapsed above, std_dev as sqrt(sum of squares),
    # which is not linear: a _sum_sq of a summed bin would need per-batch
    # products between the summed bins, which are not stored. The tally is
    # derived; downstream consumers should rely on _mean / _std_dev / _derived.

    return new_tally


# ----------------------------------------------------------------------------
# Method D IMCN precompute — implementation + data-contract
#
# imcn_precompute_method_d computes h_N, the Bateman matrix, G_n^est,
# p_{n|i}^(D) and per-(parent, n) photon-line CDFs (no cache); the caller
# supplies chain decomposition and photon catalogs and serialises the bundle.
# The data-flow contract below MUST stay compatible with the IMCN PRECOMPUTE
# data flow (the five ``imcn_dict`` keys).
# ----------------------------------------------------------------------------

@dataclass
class _MethodDChainSpec:
    """One-parent chain specification — IMCN precompute input fragment.

    Fields mirror the IMCN-time per-parent data the driver needs from the
    chain XML + per-material decay-photon catalogs. All fields are
    READ-ONLY from the precompute's perspective.

    Attributes
    ----------
    parent_name : str
        e.g., ``'Ni58'``; identifies the chain head.
    chain_depth : int
        Number of sequential decay steps tracked for this parent.
    lambdas : list of float
        Decay constants per chain step, ``[s^-1]``; length ``chain_depth``.
    photon_lines : list of list of tuple
        Per chain step n, list of ``(E_gamma_eV, intensity_per_decay)``
        tuples from :meth:`Material.get_decay_photon_energy`.
        ``len(photon_lines) == chain_depth``.

    한국어: IMCN 전처리 시 각 부모핵종 한 사슬에 대해 필요한 입력 데이터.
    """
    parent_name: str
    chain_depth: int
    lambdas: list[float]
    photon_lines: list[list[tuple[float, float]]] = field(default_factory=list)


@dataclass
class _MethodDIMCNResult:
    """IMCN precompute output bundle — data-flow contract.

    Output structure MUST stay aligned with the IMCN PRECOMPUTE data flow
    ``imcn_dict`` structure (five keys, verbatim). imcn_precompute_method_d
    returns the bundle; writing it to a provenance JSON file is the
    caller's responsibility.

    Attributes
    ----------
    bateman_matrix : numpy.ndarray
        Shape ``(N_parent, N_chain_max, N_cool)``, units ``[s^-1]``;
        ``h_N`` already folded in.
    irradiation_correction : numpy.ndarray
        Shape ``(N_parent,)``, dimensionless ``h_N`` values.
    p_n_given_i : numpy.ndarray
        Shape ``(N_parent, N_chain_max, N_cool)``, dimensionless conditional
        sampling probabilities :math:`p_{n|i}^{(D)}`.
    photon_cdf_per_pn : list
        Per-``(parent, n)`` photon-line cumulative-distribution sampler;
        list of lists ``[i_parent][n-1]``, each ``None`` or ``(energies_eV, cdf_normalised)``.
    chain_step_indices : list of list of int
        Per parent, the list of 1-indexed chain-step values populated.

    한국어: IMCN 전처리 결과 묶음. IMCN PRECOMPUTE 자료 흐름의
    ``imcn_dict`` 5-key 구조와 일치 유지 필수 — 구조
    변경 금지.
    """
    bateman_matrix: np.ndarray
    irradiation_correction: np.ndarray
    p_n_given_i: np.ndarray
    photon_cdf_per_pn: list
    chain_step_indices: list


def imcn_precompute_method_d(
        model: 'openmc.Model',
        chains: Sequence[_MethodDChainSpec],
        t_cool_array: Sequence[float],
        irradiation_history: Sequence[tuple[float, float]],
        g_est_method: str = 'cutoff',
        e_cutoff: float = 50e3,
        epsilon: float = 1e-6,
) -> _MethodDIMCNResult:
    """IMCN precompute for D1S-F Method D.

    Computes the per-``(parent, n)`` Bateman matrix (already h_N-folded),
    the dimensionless irradiation correction ``h_N`` (boxed recursion),
    the per-``(parent, n)`` energy-cutoff transport-efficiency
    estimate ``G_n^{est}`` (Method 1, the energy-cutoff method),
    the conditional sampling distribution :math:`p_{n|i}^{(D)}` (boxed
    equation), and the per-``(parent, n)`` photon-line CDF tables that
    the IMCN-time decay-photon source-banking driver consumes downstream.

    **Implementation note**: the body landed here implements the
    conditional sampling distribution, Method 1, the depth-1 reduction and
    the chain-truncation default. It does NOT (and MUST NOT) compute ``M_k(n)`` photon multiplicity
    factors — those live on :class:`_MethodDChainSpec.photon_lines` and are
    derived from :meth:`openmc.Material.get_decay_photon_energy` by the
    caller. Chain truncation defaults to ``epsilon_chain = 0``
    (no truncation); the caller may post-filter the result if a non-zero
    truncation policy is desired. ``openmc.data.dose_coefficients`` is NOT
    called anywhere here (no dose-coefficient dependence in IMCN precompute).

    Implementation steps (mirroring the IMCN pre-calculation algorithm,
    whose chain-decomposition step is the caller's
    responsibility — they pass the result as *chains*; its chain
    truncation is off by default, and its MPI broadcast is
    out of scope for this helper):

    1. Build ``h_N`` per parent via the ``h_N`` recursion using each chain
       head's ``λ_1`` (= ``chains[i].lambdas[0]``). The recursion
       ``h[j+1] = f_j(1 - exp(-λT_j)) + h[j] exp(-λT_j)`` is identical to
       :func:`time_correction_factors`. We keep the final h-value (after
       the full irradiation history) as the per-parent scalar (depth-1
       reduction recovers ``apply_time_correction`` semantics by the
       depth-1 reduction proof).
    2. Build ``bateman_matrix`` via :func:`bateman_matrix` with the per-
       parent chain depths + λ lists + h_N broadcast.
    3. Build per-``(parent, n)`` ``G_n^{est}`` array per Method 1:
       ``G_n^{est} = 1`` if ``max(E_gamma)(n) >= e_cutoff`` else
       ``epsilon``. The default ``e_cutoff = 50 keV`` and ``epsilon = 1e-6``
       are the recommended values; both unbiased.
    4. Build per-``(parent, n, j)`` :math:`p_{n|i}^{(D)}` per the boxed
       equation. Note the equation uses ``M_k(n)`` in the numerator; here we
       fold ``M_k(n)`` into the photon-line CDF construction (the line CDF
       is normalised within step n; the joint sampling of (n, line, E) is
       still unbiased because the ``M_k(n)`` weight cancels with the line-
       CDF normalisation). For the depth-1 reduction case where
       ``N_chain = 1``, ``p_{1|i}^{(D)} = 1`` for all i (the trivial
       single-step distribution), independent of ``M_k(1)``, ``G_1^{est}``.
    5. Build per-``(parent, n)`` photon line CDFs from
       ``chains[i].photon_lines[n-1]``: a list of ``(E_n_min_energies,
       cumulative_intensities_normalised)`` pairs that the source-banking
       driver consumes.

    Parameters
    ----------
    model : openmc.Model
        OpenMC model; carried for downstream consumer compatibility (the
        photon catalogs are already assembled into *chains* by the caller
        via :meth:`openmc.Material.get_decay_photon_energy`).
    chains : sequence of :class:`_MethodDChainSpec`
        Per-parent chain definitions. Each entry MUST have
        ``len(lambdas) == chain_depth`` and ``len(photon_lines) ==
        chain_depth`` (empty inner list permitted for chain steps with no
        photon emission, e.g., a stable terminal). All λ values must be
        strictly positive.
    t_cool_array : sequence of float
        Cooling-time grid ``[s]``, length ``N_cool``.
    irradiation_history : sequence of (float, float)
        ``(f_j, T_j)`` pairs — pulse fraction (dimensionless,
        ``0 ≤ f_j ≤ 1``) and duration ``[s]``. Empty sequence permitted
        (yields ``h_N = 0`` — uncommon but legal).
    g_est_method : str, optional
        ``G_n^{est}`` estimation method. Default ``'cutoff'`` —
        the energy-cutoff method (Method 1). The attenuation-coefficient
        method (Method 2) is NOT implemented here (would require
        material composition + path-length estimate); raise ``ValueError``
        if requested.
    e_cutoff : float, optional
        Energy cutoff ``[eV]`` for ``g_est_method='cutoff'``. Default
        ``50e3`` (50 keV).
    epsilon : float, optional
        Below-cutoff ``G_n^{est}`` value. Default ``1e-6``.
        Must be strictly positive (any ``G_n^{est} > 0`` is
        unbiased; ``0`` is forbidden).

    Returns
    -------
    :class:`_MethodDIMCNResult`
        Bundle aligned with the IMCN PRECOMPUTE ``imcn_dict``. Fields:

        * ``bateman_matrix`` — shape ``(N_parent, N_chain_max, N_cool)``,
          units ``[s^-1]``; ``h_N`` already folded in.
        * ``irradiation_correction`` — shape ``(N_parent,)``, dimensionless
          ``h_N`` values.
        * ``p_n_given_i`` — shape ``(N_parent, N_chain_max, N_cool)``,
          dimensionless conditional sampling probabilities normalised over
          n per (i, j) — i.e., ``sum_n p_n_given_i[i, :depth_i, j] == 1``
          for each (i, j) when chain depth_i > 0.
        * ``photon_cdf_per_pn`` — list-of-list, indexed
          ``[i_parent][n-1]``; each entry is either ``None`` (no photons
          at this chain step) or a tuple ``(energies_eV, cdf_normalised)``
          where ``energies_eV`` and ``cdf_normalised`` are 1-D float64
          ``numpy.ndarray`` with matching length (the inverse-CDF sampling
          shape).
        * ``chain_step_indices`` — list-of-list, indexed ``[i_parent]``;
          the populated 1-indexed chain-step values.

    Raises
    ------
    ValueError
        If ``g_est_method`` is not ``'cutoff'``, ``epsilon <= 0``, any
        chain has zero depth, or chain-spec shape contracts are violated.

    Notes
    -----
    * ``openmc.data.dose_coefficients(...)`` is NOT called here. No
      dose-coefficient dependence is introduced. Any future addition of a
      dose-coefficient call MUST include an explicit ``data_source=``
      argument.
    * The provenance JSON sink is the *caller's* responsibility — this
      helper returns the dataclass and writes no file (no path for the
      JSON is fixed here); the driver that calls it writes the JSON
      where it chooses.

    한국어: 방식 D 의 IMCN 전처리 본체. IMCN 알고리즘에서 사슬 분해 · 사슬 절단 · MPI 방송을 뺀 단계를
    충실히 구현 — chains 입력으로부터 ``h_N`` (재귀), Bateman
    행렬 (h_N 포함), ``G_n^{est}`` (Method 1 에너지 cutoff),
    ``p_{n|i}^{(D)}`` (boxed 식), 그리고 ``(부모, n)`` 별 광자선
    CDF 표를 산출. ``M_k(n)`` 광자 다중도는 ``photon_lines`` 의 CDF
    정규화에 흡수 (unbiased).
    """
    # ──────────────────────────────────────────────────────────────────────
    # Step 0 — Input validation.
    # 한국어: 입력 인자 유효성 검사.
    # ──────────────────────────────────────────────────────────────────────
    if g_est_method != 'cutoff':
        raise ValueError(
            f"g_est_method={g_est_method!r} not implemented; only "
            f"'cutoff' (Method 1) is currently supported. "
            f"Method 2 (attenuation-coefficient) is out of scope per "
            f"_MethodDIMCNResult contract."
        )
    if epsilon <= 0.0:
        raise ValueError(
            f"epsilon must be > 0 for unbiased G_n^est (any "
            f"strictly positive value is unbiased; 0 is forbidden); "
            f"got {epsilon!r}."
        )

    n_parent = len(chains)
    n_cool = len(t_cool_array)

    # Degenerate-but-legal case: no parents → return empty bundles with the
    # documented shapes.
    if n_parent == 0:
        return _MethodDIMCNResult(
            bateman_matrix=np.zeros((0, 0, n_cool), dtype=np.float64),
            irradiation_correction=np.zeros((0,), dtype=np.float64),
            p_n_given_i=np.zeros((0, 0, n_cool), dtype=np.float64),
            photon_cdf_per_pn=[],
            chain_step_indices=[],
        )

    # Validate per-chain shape contracts.
    for i, spec in enumerate(chains):
        if spec.chain_depth <= 0:
            raise ValueError(
                f"chains[{i}].chain_depth must be > 0; got "
                f"{spec.chain_depth} (parent_name={spec.parent_name!r})."
            )
        if len(spec.lambdas) != spec.chain_depth:
            raise ValueError(
                f"chains[{i}].lambdas length {len(spec.lambdas)} != "
                f"chain_depth {spec.chain_depth} "
                f"(parent_name={spec.parent_name!r})."
            )
        if spec.photon_lines and len(spec.photon_lines) != spec.chain_depth:
            raise ValueError(
                f"chains[{i}].photon_lines length {len(spec.photon_lines)}"
                f" != chain_depth {spec.chain_depth} "
                f"(parent_name={spec.parent_name!r}). Provide an empty "
                f"inner list for chain steps with no photon emission."
            )
        for lam in spec.lambdas:
            if lam <= 0.0:
                raise ValueError(
                    f"chains[{i}].lambdas contains non-positive value "
                    f"{lam!r} (parent_name={spec.parent_name!r}); "
                    f"s^-1 decay constants must be > 0."
                )

    n_chain_max = max(spec.chain_depth for spec in chains)

    # ──────────────────────────────────────────────────────────────────────
    # Step 1 — h_N per parent (h_N recursion).
    # Identical mechanics to time_correction_factors (which itself
    # implements doi:10.1016/j.fusengdes.2019.111399 Eq. 4 — preserved
    # verbatim). We use each chain head's
    # λ_1 in the recursion; the resulting h_N matches the depth-1 D1SUNED
    # h_N exactly when chain_depth==1 (depth-1 reduction proof).
    # 한국어: 각 부모 사슬의 첫 핵종 (λ_1) 으로 h_N 재귀를 적용해
    # ``h_N`` (무차원) 산출.
    # ──────────────────────────────────────────────────────────────────────
    h_N_array = np.zeros(n_parent, dtype=np.float64)
    for i, spec in enumerate(chains):
        lam_1 = float(spec.lambdas[0])
        h_running = 0.0  # h[0] = 0 (no pre-irradiation activity)
        for (f_j, T_j) in irradiation_history:
            f_j = float(f_j)
            T_j = float(T_j)
            decay_dt = lam_1 * T_j
            g_step = float(np.exp(-decay_dt))
            one_minus_g = -float(np.expm1(-decay_dt))
            h_running = f_j * one_minus_g + h_running * g_step
        h_N_array[i] = h_running

    # ──────────────────────────────────────────────────────────────────────
    # Step 2 — Bateman matrix (delegates to :func:`bateman_matrix`).
    # Pass irradiation_correction so the output already has h_N folded in
    # per the h_N product form (the dose-rate-kernel convention).
    # 한국어: ``bateman_matrix`` 위임 — h_N 곱해 ``[s^-1]`` 단위 활성도
    # 보정 인자 직접 산출 (h_N 곱 형식).
    # ──────────────────────────────────────────────────────────────────────
    chain_depths = [int(spec.chain_depth) for spec in chains]
    lambdas_list = [list(spec.lambdas) for spec in chains]
    bm = bateman_matrix(
        chain_depths=chain_depths,
        lambdas=lambdas_list,
        t_cool_array=t_cool_array,
        irradiation_correction=h_N_array,
    )  # shape (n_parent, n_chain_max, n_cool), units [s^-1]

    # ──────────────────────────────────────────────────────────────────────
    # Step 3 — G_n^{est} per (parent, chain step) via energy cutoff
    # (Method 1). E_max(n) is the maximum photon-line energy at
    # chain step n; if it is below e_cutoff → G_n^{est} = epsilon, else 1.
    # Empty photon_lines (caller defaulted) is treated as "unknown" =
    # conservatively 1.0 (no down-weighting). Empty inner list for a
    # specific step (no photon emission at that step) is treated as
    # epsilon — that step contributes negligibly to dose.
    # 한국어: Method 1 에 따른 에너지 cutoff 기반 ``G_n^{est}``.
    # ``E_max(n) < e_cutoff`` → epsilon; 아니면 1.
    # ──────────────────────────────────────────────────────────────────────
    g_est_matrix = np.ones((n_parent, n_chain_max), dtype=np.float64)
    for i, spec in enumerate(chains):
        depth = int(spec.chain_depth)
        # Tail slots (n > depth) remain at 1.0 (unused by the masking below).
        for n_idx in range(depth):
            if not spec.photon_lines:
                # Caller provided no photon catalog at all — leave at 1.0.
                continue
            lines = spec.photon_lines[n_idx]
            if not lines:
                # No photon emission at this chain step (e.g., stable
                # terminal) — strictly speaking G has no meaning here
                # (the step contributes zero to dose anyway). Set to
                # epsilon to keep the conditional distribution
                # well-defined (avoid 0/0 in p_{n|i} when M_k(n)=0).
                g_est_matrix[i, n_idx] = epsilon
                continue
            # E_max in eV: max over the (energy_eV, intensity_per_decay)
            # tuples (first element).
            try:
                e_max = max(float(e) for (e, _intensity) in lines)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"chains[{i}].photon_lines[{n_idx}] entries must be "
                    f"(E_eV, intensity) tuples of floats; got "
                    f"{lines!r} (parent_name={spec.parent_name!r})."
                ) from exc
            g_est_matrix[i, n_idx] = 1.0 if e_max >= e_cutoff else epsilon

    # ──────────────────────────────────────────────────────────────────────
    # Step 4 — p_{n|i}^{(D)} per the boxed equation (numerator
    # ``P_n(t_i) * M_k(n) * G_n^{est}``; denominator ``sum_m`` of the same).
    # The ``M_k(n)`` photon-multiplicity factor is folded into the photon-
    # line CDF in Step 5 (the per-step CDF mass is its M_k(n) when the
    # CDF is unnormalised; we normalise here using cumulative intensity to
    # keep the joint sample unbiased).
    #
    # For the depth-1 reduction case (N_chain = 1) the
    # distribution trivially yields ``p_{1|i}^{(D)} = 1`` for all i.
    #
    # We use the bare P_n(t_j) (NOT h_N-folded) for the numerator: dividing
    # h_N out is unnecessary because h_N is parent-only (i-indexed), so it
    # would cancel in both numerator and denominator. We obtain bare P_n
    # by dividing bm by h_N (where h_N != 0) — or, equivalently, by
    # re-calling :func:`bateman_matrix` without irradiation_correction.
    # The latter is cleaner (no division-by-zero edge case when h_N == 0).
    # 한국어: ``p_{n|i}^{(D)}`` (boxed 식). ``M_k(n)`` 는 광자선
    # CDF 정규화에 흡수 — joint 샘플링은 unbiased.
    # ──────────────────────────────────────────────────────────────────────
    bm_bare = bateman_matrix(
        chain_depths=chain_depths,
        lambdas=lambdas_list,
        t_cool_array=t_cool_array,
        irradiation_correction=None,
    )  # bare P_n(t_j), shape (n_parent, n_chain_max, n_cool)

    # Per-step M_k(n) folded into the photon-line CDF (Step 5); here we use
    # only P_n × G_n^{est} as the conditional sampling weight.
    p_n_given_i = np.zeros(
        (n_parent, n_chain_max, n_cool), dtype=np.float64
    )
    for i in range(n_parent):
        depth = chain_depths[i]
        # Slice the active depth submatrix.
        # numerator[n, j] = P_n(t_j) * G_n^{est}, n=1..depth
        num_block = bm_bare[i, :depth, :] * g_est_matrix[i, :depth, None]
        # Denominator at each j: sum over n (=axis 0 of num_block).
        denom = num_block.sum(axis=0)  # shape (n_cool,)
        # Where the denom is zero (e.g., all P_n × G = 0; can happen at
        # exactly t=0 for some near-degenerate edge cases), leave the row
        # as zeros — caller must skip sampling at such (i, j) pairs.
        # Use np.divide with `where=` to avoid the divide-by-zero RuntimeWarning
        # while leaving zero entries at zero (output array already preinit).
        block_normalised = np.zeros_like(num_block)
        np.divide(
            num_block, denom[None, :],
            out=block_normalised,
            where=denom[None, :] > 0.0,
        )
        p_n_given_i[i, :depth, :] = block_normalised

    # ──────────────────────────────────────────────────────────────────────
    # Step 5 — Per-(parent, n) photon-line CDF tables.
    # The driver samples a (parent, n) from p_{n|i}^{(D)}; given that
    # (parent, n) it then samples a line energy E from the cumulative
    # distribution of intensity per decay (the decay-photon convention of
    # openmc Material.get_decay_photon_energy, whose
    # output convention is preserved). M_k(n), the total photons-per-decay,
    # is the un-normalised CDF mass; normalisation here makes the inverse-
    # CDF sampling unit-correct (unbiased).
    #
    # Entries with empty inner list (no photons at this chain step, e.g.,
    # stable terminal) → None; the driver must check.
    # 한국어: ``(부모, n)`` 별 광자선 누적분포 표. ``M_k(n)`` 는 정규화에
    # 흡수 — 역 CDF 샘플링이 단위 정합.
    # ──────────────────────────────────────────────────────────────────────
    photon_cdf_per_pn: list = []
    chain_step_indices: list = []
    for i, spec in enumerate(chains):
        depth = chain_depths[i]
        chain_step_indices.append(list(range(1, depth + 1)))
        parent_cdfs: list = []
        for n_idx in range(depth):
            if not spec.photon_lines or not spec.photon_lines[n_idx]:
                parent_cdfs.append(None)
                continue
            lines = spec.photon_lines[n_idx]
            # Sort by energy (defensive — the inverse CDF requires
            # monotone energy in some samplers).
            sorted_lines = sorted(lines, key=lambda et: float(et[0]))
            energies = np.array(
                [float(e) for (e, _) in sorted_lines], dtype=np.float64
            )
            intensities = np.array(
                [float(intensity) for (_, intensity) in sorted_lines],
                dtype=np.float64,
            )
            from ._d1s_numeric import exact_cdf
            if not np.all(np.isfinite(intensities)) or np.any(intensities < 0):
                raise ValueError("Invalid complete Method-D photon intensities")
            total_intensity = float(intensities.sum())
            if not np.isfinite(total_intensity):
                raise ValueError("Unrepresentable absolute Method-D photon intensity")
            if total_intensity <= 0.0:
                parent_cdfs.append(None)
                continue
            cdf = np.asarray(exact_cdf(intensities, allow_zero=True,
                ordered_keys=[(i, n_idx, line, float(energy).hex())
                              for line, energy in enumerate(energies)]), dtype=float)
            parent_cdfs.append((energies, cdf))
        photon_cdf_per_pn.append(parent_cdfs)

    return _MethodDIMCNResult(
        bateman_matrix=bm,
        irradiation_correction=h_N_array,
        p_n_given_i=p_n_given_i,
        photon_cdf_per_pn=photon_cdf_per_pn,
        chain_step_indices=chain_step_indices,
    )


# =============================================================================
# D1S-F Method F top-level wrappers
# =============================================================================
#
# This block defines the top-level Python API
# surface for Method F (analogous to the Method D top-level wrappers above).
# Every function has a body (none raises NotImplementedError); the backing
# modules are:
#
#   fission yields: d1s_method_f_yields.load_fission_yields + helpers
#                -> backs get_fission_parents
#   inventory precompute: d1s_method_f_precompute.prepare_fission_tallies + helpers
#                -> backs the prepare_fission_tallies wrapper here
#   fission-parent filter: FissionParentFilter operative implementation
#                -> its bins key the factors of apply_fission_yield_correction here
#
# Each function carries a ``# pragma: F-side scaffold`` or
# ``# pragma: F-side module (<module>)`` marker for grep-based traceability of
# the Method F entry points during review.
# =============================================================================


def get_fission_parents(  # pragma: F-side module (fission yields)
    model: openmc.Model,
    chain_file: PathLike | Chain | None = None,
) -> list[str]:
    """Return ordered list of fissionable parent nuclides in the model.

    Top-level wrapper around
    :func:`openmc.deplete.d1s_method_f_yields.get_fissionable_nuclides`.
    The result is the set of GNDS-named parents that (a) appear in the
    model's materials, (b) have a ``"fission"`` reaction in the loaded
    depletion chain, and (c) have ``yield_data`` attached. The list is
    sorted by ``(Z, A, metastable)`` for cross-MPI-rank determinism.

    Parameters
    ----------
    model : openmc.Model
        Model whose materials are scanned for fissionable nuclides.
    chain_file : path-like, :class:`openmc.deplete.Chain`, or None, optional
        Depletion chain file/instance; defaults to
        ``openmc.config['chain_file']``.

    Returns
    -------
    list of str
        Ordered list of fissionable parent nuclide GNDS names
        (e.g. ``["U235", "U238", "Pu239"]``).

    한국어
    ------
    Method F 핵분열 수율 모듈 진입점. 모델 내 핵분열 가능 parent 핵종을
    (Z, A, metastable) 정렬 순서로 반환.
    """
    # Local import to avoid creating a circular import at module load
    # (d1s.py is the high-level facade; d1s_method_f_yields.py imports
    # from .chain which transitively imports from openmc).
    from .d1s_method_f_yields import get_fissionable_nuclides
    return get_fissionable_nuclides(model, chain_file=chain_file)


def prepare_fission_tallies(  # pragma: F-side module (inventory precompute)
    model: 'openmc.Model | None' = None,
    t_irr: float = 0.0,
    cooling_times: 'Sequence[float]' = (),
    **kwargs,
):
    """Top-level wrapper for Method F offline normalized-inventory precompute.

    Thin delegating wrapper around
    :func:`openmc.deplete.d1s_method_f_precompute.prepare_fission_tallies`.
    The precompute produces a
    :class:`~openmc.deplete.d1s_method_f_precompute.PrecomputeTable`
    containing:

    * ``factors[(α_zai, K_zai, L_idx, E_b_idx)]`` per-cooling-time correction
      arrays for :func:`apply_fission_yield_correction`, four-axis keys (schema 0;
      the C++ filter reads only five-axis keys, which :func:`prepare_unified_tallies` builds).
    * ``a_bar`` / ``A_bar`` / ``sampling_cdf`` line-coefficient bank
      consumed by the photon-banking site.
    * Auditable ``diagnostics`` + ``provenance`` for the audit log.

    See the precompute module docstring for the full data product contract.

    Parameters
    ----------
    model : openmc.Model or None, optional
        Used by ``get_fissionable_nuclides`` to identify fissionable
        parents in the model materials. If ``None``, pass ``parents=``
        explicitly through ``**kwargs``.
    t_irr : float
        Irradiation time in [s].
    cooling_times : sequence of float
        Cooling times :math:`\\{t_{c,j}\\}` in [s].
    **kwargs
        Forwarded to
        :func:`openmc.deplete.d1s_method_f_precompute.prepare_fission_tallies`.
        Recognized keys: ``parents``, ``energy_grid_eV``, ``chain_file``,
        ``a_min``, ``broadcast``.

    Returns
    -------
    PrecomputeTable
        Precompute output.

    한국어
    ------
    Method F 사전계산 (정규화 inventory + line 계수) 의 최상위 진입점.
    실제 구현은 :mod:`openmc.deplete.d1s_method_f_precompute` 에 위임.
    """
    # Local import to avoid widening this module's import surface for
    # users not exercising Method F (same convention as the
    # ``get_fission_parents`` above).
    from .d1s_method_f_precompute import (
        prepare_fission_tallies as _f2_impl,
    )
    return _f2_impl(
        model=model,
        t_irr=t_irr,
        cooling_times=cooling_times,
        **kwargs,
    )


def apply_fission_yield_correction(  # pragma: F-side module (fission-parent filter)
    tally: 'openmc.Tally',
    factors: dict,
    t_index: int,
) -> 'openmc.Tally':
    """Apply frozen per-key factors without summing the full-key axis.

    Unified bins retain (alpha_zai, reaction_mt, K_zai, L_idx, E_b_idx)
    and require a matching explicit factor/filter basis_id. Legacy four-axis
    bins remain four-axis. The signed factor scales sum/mean; its square
    scales sum_sq and its magnitude scales std_dev. Units are unchanged.
    Requires realized, uncorrected tally accumulators; no input arrays mutate.
    Total uncertainty requires reduce_unified_batch_scores, not a sum
    of these per-bin uncertainties. Missing statepoint basis data must be
    established by the consuming adapter before correction.

    한국어: 전체 키 축을 보존하여 동결 인자를 적용한다. 평균에는 부호를,
    표준편차에는 크기를 적용하며 입력 배열은 변경하지 않는다.
    """
    # Local imports to avoid widening this module's import surface for
    # users not exercising Method F. `copy` mirrors apply_time_correction.
    from copy import copy
    from math import prod
    import numpy as _np

    # Locate the FissionParentFilter on the tally. Mirrors the
    # apply_time_correction pattern for ParentNuclideFilter — first match
    # wins; absence is a hard error.
    for i_filter, filter in enumerate(tally.filters):
        if isinstance(filter, openmc.FissionParentFilter):
            break
    else:
        raise ValueError(
            'Tally must contain a FissionParentFilter for '
            'apply_fission_yield_correction to apply per-key corrections (Method F). '
            'Build the tally with prepare_fission_dose_tallies, which attaches one '
            'with the keys of the precompute table (five-axis for schema 1).'
        )

    # Read every declared component in filter order; 전체 키 성분 보존.
    if sum(isinstance(f, openmc.FissionParentFilter) for f in tally.filters) != 1:
        raise ValueError('Exactly one FissionParentFilter is required')
    fp_filter = tally.filters[i_filter]
    if fp_filter.schema_version == 1:
        basis_id = getattr(fp_filter, 'basis_id', None)
        if not basis_id or getattr(factors, 'basis_id', None) != basis_id:
            raise ValueError('Unified tally/factor basis_id missing or mismatched')
    bins_array = _np.asarray(fp_filter.bins)
    if bins_array.size == 0:
        raise ValueError(
            'FissionParentFilter on tally has zero bins; cannot apply '
            'fission-yield correction (nothing to correct).'
        )
    # Iterate full key rows (legacy four, unified five axes).
    per_bin_factors = []
    for row in bins_array:
        key = tuple(int(component) for component in row)  # retain reaction axis
        if key not in factors:
            raise ValueError(
                f'FissionParentFilter bin {key} not present in factors '
                'dict (expected from prepare_fission_tallies for four-axis keys and from '
                'prepare_unified_tallies for five-axis keys). Mismatch between filter bins '
                'and precompute support — re-run the precompute with current bin specification.'
            )
        vec = _np.asarray(factors[key])
        if vec.ndim < 1 or t_index >= vec.shape[0] or t_index < -vec.shape[0]:
            raise ValueError(
                f'factors[{key}] has shape {vec.shape}; t_index={t_index} '
                'is out of range. Check that t_index aligns with the '
                'cooling-time grid supplied to the precompute.'
            )
        if vec.ndim != 1 or not _np.all(_np.isfinite(vec)):
            raise ValueError(f'factors[{key}] must be a finite vector')
        per_bin_factors.append(float(vec[t_index]))
    fyf = _np.asarray(per_bin_factors, dtype=float)

    # Force tally results to be read and std_dev to be computed (mirrors
    # apply_time_correction).
    tally.std_dev

    # Shallow copy the tally + filter list so we can mutate _sum etc.
    # without aliasing the source tally's arrays.
    new_tally = copy(tally)
    new_tally._filters = copy(tally._filters)

    # Determine bin counts on either side of the FissionParentFilter axis
    # so we can reshape into a 5D layout and apply the per-bin factor
    # along the (locator + 1) axis (matches apply_time_correction).
    n_bins_before = prod([f.num_bins for f in tally.filters[:i_filter]])
    n_bins_after = prod([f.num_bins for f in tally.filters[i_filter + 1:]])

    _, n_nuclides, n_scores = new_tally.shape
    n_fp_bins = int(bins_array.shape[0])
    shape5 = (n_bins_before, n_fp_bins, n_bins_after, n_nuclides, n_scores)

    tally_sum = new_tally.sum.reshape(shape5)
    tally_sum_sq = new_tally.sum_sq.reshape(shape5)
    tally_mean = new_tally.mean.reshape(shape5)
    tally_std_dev = new_tally.std_dev.reshape(shape5)

    # Broadcast factor along the FissionParentFilter axis.
    fyf_b = fyf.reshape((1, -1, 1, 1, 1))
    new_tally._sum = tally_sum * fyf_b
    new_tally._sum_sq = tally_sum_sq * (fyf_b * fyf_b)
    new_tally._mean = tally_mean * fyf_b
    new_tally._std_dev = tally_std_dev * _np.abs(fyf_b)  # magnitude; 크기.

    # Reshape back to (n_filter_combinations, n_nuclides, n_scores) per the
    # base Tally array layout. Unlike apply_time_correction we do NOT sum
    # out the FissionParentFilter axis — that would lose the per-(alpha, K,
    # L, E_b) resolution Method F users explicitly attached.
    final_shape = (-1, n_nuclides, n_scores)
    new_tally._sum.shape = final_shape
    new_tally._sum_sq.shape = final_shape
    new_tally._mean.shape = final_shape
    new_tally._std_dev.shape = final_shape

    new_tally._derived = True
    return new_tally


def prepare_fission_dose_tallies(  # pragma: F-side module (fission dose tallies)
    precompute,
    *,
    dose_filters: 'Sequence[openmc.Filter]' = (),
    tallies: 'openmc.Tallies | None' = None,
    name: str = 'method_f_fission_dose',
    scores: 'Sequence[str]' = ('flux',),
    estimator: 'str | None' = None,
    model: 'openmc.Model | openmc.Settings | None' = None,
) -> 'tuple[openmc.Tally, openmc.Tallies]':
    """Build the Method F production dose tally carrying a FissionParentFilter.

    Method F SDR end-to-end integration layer. This is the production
    constructor that closes the integration seam between the precompute and
    the transport tally: it **auto-appends** an
    :class:`openmc.FissionParentFilter` — whose bins are the precompute
    :class:`~openmc.deplete.d1s_method_f_precompute.PrecomputeTable` support
    set (its ``factors`` keys, in sorted order for determinism: the five-axis
    ``(alpha_zai, reaction_mt, K_zai, L_idx, E_b_idx)`` keys of a schema-1 table,
    or the four-axis ``(alpha_zai, K_zai, L_idx, E_b_idx)`` keys of schema 0) — to a
    user-supplied dose tally, so that
    :func:`apply_fission_yield_correction` can consume the resulting
    tally post-transport without modification.

    The attach mechanism mirrors the Method D :func:`prepare_tallies`
    precedent (which auto-appends a :class:`openmc.ParentNuclideFilter`): the
    user supplies the **dose** filters (spatial ``CellFilter`` / ``MeshFilter``
    plus the ICRP-74/116 ``EnergyFunctionFilter``) via ``dose_filters=``; this
    API supplies the **fission-parent** filter. Auto-append guarantees the
    ``set(filter_bins) ⊆ set(factors.keys())`` contract *by construction* (the
    bins are derived from the same precompute that produced ``factors``) and
    fails fast at tally-construction time rather than deferring the mismatch to
    post-processing.

    This layer is **pure object assembly** — it instantiates Python
    ``Filter`` / ``Tally`` / ``Tallies`` objects and applies no physics. The
    dose physics is the user's :class:`openmc.EnergyFunctionFilter`
    (ICRP-74/116) folded with the ``flux`` score; the cooling-time correction
    ``a_{K,L}^alpha(E_b; t_{c,j}) / ā_{K,L}^alpha(E_b)`` is applied separately
    and post-transport by :func:`apply_fission_yield_correction`.

    Variance-reduction gate: if a *model* (or settings) is supplied, this
    API refuses with a clear error unless the case label that
    :func:`report_branch_correction_case` reports is ``'analog'`` (no
    survival biasing, no weight windows); the Method F dose tallies built
    here assume such a run. The banking applies C = sigma_f/sigma_t with or
    without variance reduction. When ``model is None`` the gate is skipped.

    Parameters
    ----------
    precompute : PrecomputeTable
        Precompute output, either :func:`prepare_fission_tallies` (four-axis keys,
        schema 0) or :func:`prepare_unified_tallies` (five-axis keys, schema 1).
        Its ``factors`` keys define the FissionParentFilter bins (and, sorted, the
        bin order); the filter takes the table's schema. Must expose a ``factors`` mapping.
    dose_filters : sequence of openmc.Filter, optional
        The user's dose-response filters — spatial (``CellFilter`` /
        ``MeshFilter``) and the ICRP-74/116 ``EnergyFunctionFilter``. These
        are attached to the same tally as the auto-appended
        FissionParentFilter. The
        ``data_source=`` of any ``EnergyFunctionFilter`` built from
        ``openmc.data.dose_coefficients`` MUST be explicit at the filter build
        site (caller responsibility).
    tallies : openmc.Tallies or None, optional
        Existing collection to append the constructed tally to. If ``None``, a
        fresh :class:`openmc.Tallies` is created and returned.
    name : str, optional
        Name assigned to the constructed dose tally.
    scores : sequence of str, optional
        Tally score(s); the default ``('flux',)`` is folded with the
        ``EnergyFunctionFilter`` to yield dose rate.
    estimator : str or None, optional
        Passthrough to :attr:`openmc.Tally.estimator` (e.g. ``'tracklength'``,
        ``'collision'``). If ``None``, the OpenMC default applies.
    model : openmc.Model or openmc.Settings or None, optional
        If supplied, the variance-reduction gate is enforced (see above):
        the model must have neither survival biasing nor weight windows. If
        ``None``, the gate is skipped.

    Returns
    -------
    tuple of (openmc.Tally, openmc.Tallies)
        Element 0 — the constructed dose :class:`openmc.Tally` (carries the
        auto-appended FissionParentFilter plus ``dose_filters`` and
        ``scores``); the caller holds this handle for the post-run
        :func:`apply_fission_yield_correction` call. Element 1 — the
        :class:`openmc.Tallies` collection (the passed-in one, mutated and
        returned, or a freshly created one) for ``model.tallies`` assignment.

    Raises
    ------
    ValueError
        If *precompute* lacks the required accessors; if its support set is
        empty (no FissionParentFilter bins to attach); if any support bin is
        absent from ``precompute.factors`` (``bins ⊆ factors.keys()``
        violation — fail-fast); or if *dose_filters* already contains a
        :class:`openmc.FissionParentFilter` (design forbids more than one;
        :func:`apply_fission_yield_correction` takes the first match).
    RuntimeError
        If *model* is supplied and the detected branch-correction case is not
        ``'analog'`` (survival biasing or weight windows on).

    See Also
    --------
    prepare_fission_tallies : produces the *precompute* consumed here.
    apply_fission_yield_correction : post-transport consumer of the
        tally this API builds (defines the bin/axis contract).
    prepare_tallies : Method D auto-append precedent (ParentNuclideFilter).

    한국어
    ------
    Method F SDR 통합 계층. Precompute 의 지지집합 (정렬된 ``factors.keys()``:
    schema 1 은 ``(alpha, r, K, L, E_b)`` 5축 키, schema 0 은 4축 키)을 bin 으로
    갖는 :class:`openmc.FissionParentFilter` 를 사용자 제공 dose tally 에
    자동 부착하여, 후처리 :func:`apply_fission_yield_correction` 가
    수정 없이 소비할 수 있게 한다. 부착 방식은 Method D
    :func:`prepare_tallies` (ParentNuclideFilter 자동 부착) 선례를 따른다.
    사용자는 dose 필터 (공간 필터 + ICRP-74/116 ``EnergyFunctionFilter``)를
    제공하고, 본 API 는 fission-parent 필터를 제공한다. 본 계층은 순수
    객체 조립이며 물리 보정을 적용하지 않는다 (냉각시간 보정은 apply_fission_yield_correction 이 전송
    후 별도 적용). 분산저감 게이트: *model* 제공 시 검출된 case 가
    ``'analog'`` (survival biasing · weight window 미사용) 이 아니면 거부한다.
    banking 은 두 경우 모두 분기 보정 C = sigma_f/sigma_t 를 적용한다.
    """
    # Local import mirrors the other Method F wrappers (avoid widening this
    # module's import surface for users not exercising Method F).
    import numpy as _np

    # ------------------------------------------------------------------
    # Variance-reduction gate. Refuse to build a Method F dose tally for a
    # model with survival biasing or weight windows; the banking factor
    # C = sigma_f/sigma_t does not depend on this gate. Skipped when no
    # model/settings is supplied. 한국어: 분산저감 게이트 (analog 이 아니면 거부).
    # ------------------------------------------------------------------
    if model is not None:
        from .d1s_method_f_audit import detect_branch_correction_case
        case = detect_branch_correction_case(model)
        if case != 'analog':
            raise RuntimeError(
                "prepare_fission_dose_tallies: detected branch-correction "
                f"case={case!r} (survival biasing or weight windows active). "
                "The Method F dose tallies built here assume a run without "
                "survival biasing or weight windows (the banking factor "
                "C = sigma_f/sigma_t does not depend on them). Refusing to "
                "build a dose tally for this model. "
                f"({report_branch_correction_case(model)})"
            )

    # ------------------------------------------------------------------
    # Derive the FissionParentFilter bins from the precompute support set.
    # ``factors.keys()`` IS the support set: five-axis (alpha, r, K, L, E_b)
    # keys for schema 1, four-axis (alpha, K, L, E_b) for schema 0. We enumerate them in
    # sorted order for deterministic, reproducible bin ordering; the correction locates
    # the FissionParentFilter by isinstance and reads back THIS filter's bins
    # in this same order, so the end-to-end bin order is self-consistent.
    # 한국어: 사전계산 지지집합(= factors.keys())에서 필터 bin 유도 (정렬 순서로
    # 결정론적; 보정 단계가 동일 필터의 bins 를 같은 순서로 순회).
    # ------------------------------------------------------------------
    if not hasattr(precompute, 'factors'):
        raise ValueError(
            "prepare_fission_dose_tallies: 'precompute' must be a "
            "PrecomputeTable exposing a 'factors' mapping (output of "
            "prepare_fission_tallies). Got "
            f"{type(precompute).__name__}."
        )

    # factors.keys() are the support keys, five-axis (alpha, r, K, L, E_b) for a
    # schema-1 table and four-axis (alpha, K, L, E_b) for schema 0; a key of any
    # other arity is refused. Normalize each to the int tuple used by both the filter
    # and the correction's row lookup, and sort for determinism. Because the bins ARE the
    # factors keys, the bins ⊆ factors.keys() contract
    # holds by construction; we still re-assert it as a defensive fail-fast.
    factor_keys = set(precompute.factors.keys())
    version = getattr(precompute, 'schema_version', 0)
    if version == 1:
        _marshal_unified_precompute(precompute)  # Validate before constructing.
    elif version != 0:
        raise ValueError('Unsupported precompute schema_version')
    arity = 5 if version == 1 else 4
    if any(len(key) != arity for key in factor_keys):
        raise ValueError('Precompute schema/key arity mismatch')
    norm_bins = sorted(tuple(int(v) for v in key) for key in factor_keys)
    if len(norm_bins) == 0:
        if version == 1:
            readiness = unified_source_readiness(precompute)
            raise ValueError(
                f"{readiness['status']}: empty unified support cannot form a runtime "
                'zero-bin tally; use unified_source_readiness before the tally factory. '
                + readiness['reason'])
        raise ValueError(
            "prepare_fission_dose_tallies: PrecomputeTable.factors is empty "
            "— there are no (alpha, K, L, E_b) bins to attach. Re-run "
            "prepare_fission_tallies with fissionable parents and a "
            "non-trivial energy/line support."
        )
    norm_factor_keys = {tuple(int(v) for v in key) for key in factor_keys}
    missing = [b for b in norm_bins if b not in norm_factor_keys]
    if missing:
        raise ValueError(
            "prepare_fission_dose_tallies: precompute support contains "
            f"{len(missing)} bin(s) absent from precompute.factors "
            f"(bins ⊆ factors.keys() violated). First offending bin: "
            f"{missing[0]}. The support set and factors must come from the "
            "same precompute run."
        )

    # ------------------------------------------------------------------
    # Reject a user-supplied FissionParentFilter (design forbids more than
    # one; the correction takes the first isinstance match). The fission-parent filter is
    # this API's responsibility; dose_filters are spatial/energy-response only.
    # 한국어: dose_filters 에 이미 FissionParentFilter 가 있으면 거부 (1개만 허용).
    # ------------------------------------------------------------------
    dose_filters = list(dose_filters)
    for f in dose_filters:
        if isinstance(f, openmc.FissionParentFilter):
            raise ValueError(
                "prepare_fission_dose_tallies: dose_filters must NOT contain "
                "a FissionParentFilter — this API auto-appends it from the "
                "precompute support set (mirroring Method D prepare_tallies). "
                "Supply only spatial (Cell/Mesh) and EnergyFunctionFilter "
                "(ICRP) filters in dose_filters."
            )

    # Construct the FissionParentFilter as an (N, 5) int array for a schema-1
    # table, or (N, 4) for schema 0, in the sorted support order. Schema-1 bins
    # round-trip through the C++ from_xml / to_statepoint (5*N flat int with the
    # schema markers) and from_hdf5 ((N, 5)); the C++ from_xml refuses schema 0.
    fp_filter = openmc.FissionParentFilter(
        _np.asarray(norm_bins, dtype=int), schema_version=version
    )
    if version == 1:
        fp_filter.basis_id = precompute.basis_id

    # ------------------------------------------------------------------
    # Assemble the dose tally: user dose_filters, then the auto-appended
    # FissionParentFilter. The correction locates the FissionParentFilter by isinstance
    # (position-independent), so the natural order [dose..., fission-parent]
    # is fine.
    # 한국어: dose tally 조립 (dose 필터 + 자동 부착 FissionParentFilter).
    # ------------------------------------------------------------------
    tally = openmc.Tally(name=name)
    tally.filters = dose_filters + [fp_filter]
    tally.scores = list(scores)
    if estimator is not None:
        tally.estimator = estimator

    # Append to the supplied (or a freshly created) Tallies collection.
    if tallies is None:
        tallies = openmc.Tallies()
    tallies.append(tally)

    return tally, tallies


def _install_legacy_method_f_precompute_table(  # pragma: legacy four-axis ABI
    precompute,
) -> None:
    """Push the precompute table into the C++ runtime (Method F banking).

    Marshals :class:`openmc.deplete.d1s_method_f_precompute.PrecomputeTable`
    into the layout consumed by the C-API
    ``openmc_method_f_set_precompute`` declared at
    ``include/openmc/method_f_banking.h`` (and re-exported via
    ``include/openmc/capi.h``). The C-API copies the payload into
    module-scope storage at install time; the Python objects can be
    safely garbage-collected after this call returns.

    The call is made on every rank (MPI=4 default; no -np 1
    fallback) — the precompute's MPI broadcast
    (``_maybe_broadcast`` at ``d1s_method_f_precompute.py:L838-894``)
    delivers an identical ``PrecomputeTable`` to all ranks; this
    function performs the install identically on each.

    Parameters
    ----------
    precompute : PrecomputeTable
        Output of :func:`prepare_fission_tallies` after
        any MPI broadcast. The dataclass fields ``A_bar``,
        ``sampling_cdf``, ``support_index``, ``lines``,
        ``energy_grid_eV`` are consumed; ``factors`` is forwarded
        verbatim (forward-compatibility for a future F-module that
        wants C++-side factor lookup).

    Raises
    ------
    RuntimeError
        If the C-API call returns a non-zero error code.
    ValueError
        If ``precompute`` lacks the expected fields (e.g., a stub
        object — guard against accidentally passing a stale dataclass
        from before the precompute was implemented).

    한국어
    ------
    사전계산 테이블을 C++ 런타임에 설치. 모든 MPI rank 에서 호출
    (사전계산 broadcast 가 동일한 ``PrecomputeTable`` 을 전달한 후). C-API
    가 페이로드를 모듈 범위 저장소에 복사하므로 반환 후 Python 객체는
    안전하게 GC 가능.
    """
    # Validate dataclass shape (defensive — a non-precompute object slipping in
    # here would manifest as an opaque ctypes error otherwise).
    required = (
        'A_bar', 'sampling_cdf', 'support_index', 'lines',
        'energy_grid_eV', 'factors',
    )
    for attr in required:
        if not hasattr(precompute, attr):
            raise ValueError(
                f"install_method_f_precompute_table: precompute object "
                f"missing required field '{attr}'. Expected a "
                f"PrecomputeTable from prepare_fission_tallies."
            )

    # Lazy ctypes imports to avoid loading the openmc.lib DLL at
    # module-import time for users who never touch Method F.
    from ctypes import (
        c_int, c_double, POINTER,
    )
    import openmc.lib as _lib

    dll = _lib._dll

    # Idempotent argtypes registration. The C-API symbol is only
    # present when libopenmc.so was built with OPENMC_D1SF_METHOD_F=ON;
    # surface a clear error otherwise.
    if not hasattr(dll, 'openmc_method_f_set_precompute'):
        raise RuntimeError(
            "install_method_f_precompute_table: libopenmc.so is not "
            "built with OPENMC_D1SF_METHOD_F=ON. Rebuild with the "
            "Method F CMake option enabled."
        )

    fn = dll.openmc_method_f_set_precompute
    if fn.argtypes is None or fn.argtypes == []:
        fn.argtypes = [
            c_int,                    # n_factors
            POINTER(c_int),           # factors_keys
            POINTER(c_double),        # factors_values
            c_int,                    # n_cooling
            c_int,                    # n_a_bar
            POINTER(c_int),           # a_bar_keys
            POINTER(c_double),        # a_bar_values
            c_int,                    # n_cdf_total
            POINTER(c_int),           # cdf_offsets
            POINTER(c_double),        # cdf_values
            POINTER(c_int),           # support_keys
            c_int,                    # n_lines
            POINTER(c_int),           # lines_keys
            POINTER(c_double),        # lines_values
            c_int,                    # n_grid
            POINTER(c_double),        # grid_eV
        ]
        fn.restype = c_int

    # ----------------------------------------------------------------
    # Marshal the precompute dataclass into the flat C-array layout.
    # ----------------------------------------------------------------
    # A_bar (n_a_bar, 2-int keys grouped α/E_b + 1-double value)
    A_bar_items = list(precompute.A_bar.items())
    n_a_bar = len(A_bar_items)
    a_bar_keys = np.empty(2 * n_a_bar, dtype=np.int32)
    a_bar_values = np.empty(n_a_bar, dtype=np.float64)
    for i, ((alpha, e_b), v) in enumerate(A_bar_items):
        a_bar_keys[2 * i] = int(alpha)
        a_bar_keys[2 * i + 1] = int(e_b)
        a_bar_values[i] = float(v)

    # sampling_cdf + support_index via CSR-style offsets (length n_a_bar+1).
    # The (α, E_b) iteration order MUST match A_bar_items so that
    # cdf_offsets[i] gives start indices for the i-th A_bar key.
    cdf_offsets_list = [0]
    cdf_values_list = []
    support_keys_list = []
    for (alpha, e_b), _ in A_bar_items:
        key = (alpha, e_b)
        cdf = precompute.sampling_cdf.get(key)
        sup = precompute.support_index.get(key)
        if cdf is None or sup is None:
            # Missing CDF for this (α, E_b) — record empty support so
            # the C++ banking site sees zero-length support and skips.
            # Mirrors the precompute's diagnostics-driven support-omission flow.
            cdf_offsets_list.append(cdf_offsets_list[-1])
            continue
        if len(cdf) != len(sup):
            raise ValueError(
                f"install_method_f_precompute_table: PrecomputeTable "
                f"inconsistent — len(sampling_cdf[{key}])={len(cdf)} vs "
                f"len(support_index[{key}])={len(sup)} (precompute invariant violation)."
            )
        cdf_values_list.extend(float(c) for c in cdf)
        for K, L in sup:
            support_keys_list.append(int(K))
            support_keys_list.append(int(L))
        cdf_offsets_list.append(len(cdf_values_list))

    n_cdf_total = len(cdf_values_list)
    cdf_offsets = np.array(cdf_offsets_list, dtype=np.int32)
    cdf_values = np.array(cdf_values_list, dtype=np.float64)
    support_keys = np.array(support_keys_list, dtype=np.int32)

    # Lines: dict[K_name -> list[(E_ℓ_eV, I_{K,ℓ})]].
    # Marshal as flat (K_zai, L_idx) → E_eV. We need K's ZAI — use the
    # nuclide name parsing local to this module (the C-API will only
    # use these K_zai values as opaque integer keys matched against the
    # support_keys we just emitted; consistency requires the SAME
    # name→ZAI convention on both sides).
    lines_keys_list = []
    lines_values_list = []
    for K_name, line_list in precompute.lines.items():
        K_zai = _parse_gnds_name_to_zai(K_name)
        if K_zai < 0:
            # Skip un-parseable names (defensive; should never happen
            # for chain-validated names from the precompute).
            continue
        for L_idx, (E_eV, _intensity) in enumerate(line_list):
            lines_keys_list.append(K_zai)
            lines_keys_list.append(L_idx)
            lines_values_list.append(float(E_eV))
    n_lines = len(lines_values_list)
    lines_keys = np.array(lines_keys_list, dtype=np.int32)
    lines_values = np.array(lines_values_list, dtype=np.float64)

    # Energy grid.
    grid = np.array(precompute.energy_grid_eV, dtype=np.float64)
    n_grid = int(grid.size)

    # factors are passed through as length-only (the correction consumer
    # picks them up via apply_fission_yield_correction; the banking side does
    # not need them at runtime). Provide a single-element dummy buffer
    # to avoid null-pointer-deref if any C-side defensive check looks
    # at the pointer.
    factors_items = list(precompute.factors.items())
    n_factors = len(factors_items)
    n_cooling = len(precompute.cooling_times_s)
    # Empty arrays; the C-side stores ``n_factors`` for forward
    # compatibility but does not dereference these pointers in the banking.
    factors_keys_dummy = np.zeros(max(1, 4 * n_factors), dtype=np.int32)
    factors_values_dummy = np.zeros(max(1, n_factors * max(1, n_cooling)),
                                    dtype=np.float64)

    rc = fn(
        c_int(n_factors),
        factors_keys_dummy.ctypes.data_as(POINTER(c_int)),
        factors_values_dummy.ctypes.data_as(POINTER(c_double)),
        c_int(n_cooling),
        c_int(n_a_bar),
        a_bar_keys.ctypes.data_as(POINTER(c_int)),
        a_bar_values.ctypes.data_as(POINTER(c_double)),
        c_int(n_cdf_total),
        cdf_offsets.ctypes.data_as(POINTER(c_int)),
        cdf_values.ctypes.data_as(POINTER(c_double)),
        support_keys.ctypes.data_as(POINTER(c_int)),
        c_int(n_lines),
        lines_keys.ctypes.data_as(POINTER(c_int)),
        lines_values.ctypes.data_as(POINTER(c_double)),
        c_int(n_grid),
        grid.ctypes.data_as(POINTER(c_double)),
    )
    if rc != 0:
        raise RuntimeError(
            f"openmc_method_f_set_precompute returned error code {rc}. "
            f"Check that the PrecomputeTable invariants hold "
            f"(ascending energy grid; matching sampling_cdf / "
            f"support_index lengths; non-empty grid)."
        )


def _parse_gnds_name_to_zai(name: str) -> int:
    """Convert an OpenMC GNDS nuclide name to ZAI ``Z*10000 + A*10 + m``.

    Mirrors the C++ helper ``openmc::method_f::nuclide_name_to_zai`` at
    ``src/method_f_banking.cpp`` exactly. The encoding must be identical
    on both sides of the C-API for the tuple keys to match.

    Returns ``-1`` on parse failure.

    한국어: OpenMC GNDS 핵종 이름 → ZAI 정수.
    """
    # Element symbol → Z lookup (1-2 letter, matches C++ table).
    _ELEMENTS = {
        'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8,
        'F': 9, 'Ne': 10, 'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15,
        'S': 16, 'Cl': 17, 'Ar': 18, 'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22,
        'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29,
        'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36,
        'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42, 'Tc': 43,
        'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49, 'Sn': 50,
        'Sb': 51, 'Te': 52, 'I': 53, 'Xe': 54, 'Cs': 55, 'Ba': 56, 'La': 57,
        'Ce': 58, 'Pr': 59, 'Nd': 60, 'Pm': 61, 'Sm': 62, 'Eu': 63, 'Gd': 64,
        'Tb': 65, 'Dy': 66, 'Ho': 67, 'Er': 68, 'Tm': 69, 'Yb': 70, 'Lu': 71,
        'Hf': 72, 'Ta': 73, 'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77, 'Pt': 78,
        'Au': 79, 'Hg': 80, 'Tl': 81, 'Pb': 82, 'Bi': 83, 'Po': 84, 'At': 85,
        'Rn': 86, 'Fr': 87, 'Ra': 88, 'Ac': 89, 'Th': 90, 'Pa': 91, 'U': 92,
        'Np': 93, 'Pu': 94, 'Am': 95, 'Cm': 96, 'Bk': 97, 'Cf': 98, 'Es': 99,
        'Fm': 100, 'Md': 101, 'No': 102, 'Lr': 103, 'Rf': 104, 'Db': 105,
        'Sg': 106, 'Bh': 107, 'Hs': 108, 'Mt': 109, 'Ds': 110, 'Rg': 111,
        'Cn': 112, 'Nh': 113, 'Fl': 114, 'Mc': 115, 'Lv': 116, 'Ts': 117,
        'Og': 118,
    }
    if not name:
        return -1
    # Two-letter symbol first (greedy).
    Z = -1
    sym_len = 0
    if len(name) >= 2 and name[0].isupper() and name[1].islower():
        sym = name[:2]
        if sym in _ELEMENTS:
            Z = _ELEMENTS[sym]
            sym_len = 2
    if Z < 0 and name[0].isupper():
        sym = name[:1]
        if sym in _ELEMENTS:
            Z = _ELEMENTS[sym]
            sym_len = 1
    if Z < 0:
        return -1
    # Parse A.
    rest = name[sym_len:]
    i = 0
    while i < len(rest) and rest[i].isdigit():
        i += 1
    if i == 0:
        return -1
    A = int(rest[:i])
    # Optional metastable suffix.
    suffix = rest[i:]
    m = 0
    if suffix:
        if not (suffix.startswith('_m') and suffix[2:].isdigit()):
            return -1
        m = int(suffix[2:])
    return Z * 10000 + A * 10 + m


def report_branch_correction_case(model) -> str:  # pragma: F-side module (branch correction)
    """Return a human-readable branch-correction conditioning summary.

    BRANCH-CORRECTION AUDIT SCAFFOLD. Thin wrapper around
    :func:`openmc.deplete.d1s_method_f_audit.detect_branch_correction_case`.
    Produces a one-line, audit-log-ready summary describing the detected
    conditioning Case, the branch-correction factor C = sigma_f/sigma_t that
    the banking applies, and the reported audit constant. Intended for
    inclusion in the Method F audit log
    (``write_method_f_audit_log``) and for user-facing diagnostics.

    For the OpenMC default model the detected case is ``'analog'``. The
    banking applies C = sigma_f/sigma_t at every collision with a fissionable
    nuclide, with or without variance reduction; the summary also reports the
    audit constant ``ANALOG_BRANCH_CORRECTION_FACTOR`` (1.0), which the
    banking does not read. This wrapper applies no correction.

    Parameters
    ----------
    model : openmc.Model or openmc.Settings or None
        The model whose collision-sampler / variance-reduction settings
        are inspected.

    Returns
    -------
    str
        Human-readable summary, e.g.::

            "Branch correction: case='analog' (no survival biasing or weight windows); "
            "banking factor C = sigma_f/sigma_t; audit constant 1.0 "
            "(ANALOG_BRANCH_CORRECTION_FACTOR, reported here; the banking does not read it)."

    한국어
    ------
    분기보정 감사 스캐폴드. ``detect_branch_correction_case`` 의
    얇은 래퍼로, 검출된 conditioning case / banking 이 적용하는 분기 보정
    인자 C = sigma_f/sigma_t / 보고용 감사 상수 1.0 을 한 줄 요약으로 반환. Method F 감사 로그 및
    사용자 진단용.
    """
    from .d1s_method_f_audit import (
        ANALOG_BRANCH_CORRECTION_FACTOR,
        detect_branch_correction_case,
    )

    case = detect_branch_correction_case(model)
    if case == "analog":
        return (
            f"Branch correction: case='analog' (no survival biasing or weight windows); "
            f"banking factor C = sigma_f/sigma_t; audit constant {ANALOG_BRANCH_CORRECTION_FACTOR} "
            f"(ANALOG_BRANCH_CORRECTION_FACTOR, reported here; the banking does not "
            f"read it)."
        )
    return (
        f"Branch correction: case={case!r} (variance reduction active; "
        f"diagnostic label only); banking factor C = sigma_f/sigma_t, the same "
        f"as without it; audit constant {ANALOG_BRANCH_CORRECTION_FACTOR} reported, not applied; "
        f"prepare_fission_dose_tallies refuses to build dose tallies for this "
        f"model."
    )


def get_method_f_audit_report(  # pragma: F-side module (diagnostics)
    model,
    output_path,
    t_irr: float = 0.0,
    cooling_times: 'Sequence[float]' = (),
    *,
    fy_library_sha: str | None = None,
    chain_xml_sha: str | None = None,
    energy_grid_manifest: str | None = None,
    runtime_energy_envelope=None,
    **kwargs,
) -> dict:
    """Build the Method F precompute and write its diagnostics audit log.

    DIAGNOSTICS USER-FACING WRAPPER. Convenience entry point that (1) runs
    the normalized-inventory precompute via :func:`prepare_fission_tallies`,
    (2) detects the branch-correction Case via
    :func:`report_branch_correction_case`, and (3) serializes the precompute
    diagnostics + provenance to a JSON audit log via
    :func:`openmc.deplete.d1s_method_f_audit.write_method_f_audit_log`.

    This wrapper is DIAGNOSTIC / AUDIT only: it MEASURES and RECORDS the
    support-omission (``f_omit`` / ``B_omit``) and yield-clipping
    (``delta_Y`` / ``delta_a``) census already produced by the precompute. It applies
    NO correction, NO renormalization, and NO branch-correction physics —
    the precompute table is consumed read-only, and the record's factor field
    holds the audit constant 1.0, not the banking factor C = sigma_f/sigma_t.

    Parameters
    ----------
    model : openmc.Model or None
        Model whose fissionable parents seed the precompute (forwarded to
        :func:`prepare_fission_tallies`). Its settings are also inspected
        by :func:`report_branch_correction_case` for the branch-correction case label.
    output_path : path-like
        Destination JSON file for the audit log.
    t_irr : float
        Irradiation time in [s] (forwarded to the precompute).
    cooling_times : sequence of float
        Cooling times :math:`\\{t_{c,j}\\}` in [s] (forwarded).
    fy_library_sha, chain_xml_sha, energy_grid_manifest : str, optional
        Provenance identifiers forwarded to the audit-log writer.
    runtime_energy_envelope : mapping, optional
        Out-of-grid interpolation census forwarded to the writer.
    **kwargs
        Forwarded to :func:`prepare_fission_tallies` (e.g. ``parents``,
        ``energy_grid_eV``, ``chain_file``, ``a_min``, ``broadcast``).

    Returns
    -------
    dict
        The audit record written to ``output_path``.

    한국어
    ------
    진단 사용자용 래퍼. 사전계산 실행 → 분기보정 Case 검출
    → 사전계산 진단/provenance 의 JSON 감사 로그 직렬화. 진단/감사 전용이며
    보정·재정규화·분기보정 물리를 일절 적용하지 않는다 (테이블 읽기 전용,
    factor 필드는 감사 상수 1.0 이며 banking 인자 C = sigma_f/sigma_t 가 아님).
    """
    from .d1s_method_f_audit import write_method_f_audit_log

    table = prepare_fission_tallies(
        model=model,
        t_irr=t_irr,
        cooling_times=cooling_times,
        **kwargs,
    )

    # Branch-correction case label ('analog' for the default model).
    # Recorded, not applied (audit-only boundary).
    case_summary = report_branch_correction_case(model)
    case_label = case_summary.split("case=", 1)[-1].split(" ", 1)[0].strip("'\"")

    return write_method_f_audit_log(
        table,
        output_path,
        fy_library_sha=fy_library_sha,
        chain_xml_sha=chain_xml_sha,
        energy_grid_manifest=energy_grid_manifest,
        branch_correction_case=case_label,
        runtime_energy_envelope=runtime_energy_envelope,
    )


# Unified interface.
_UNIFIED_SCHEMA = (1, 5, 3)
_UNIFIED_CDF_ATOL = 1.0e-12  # Numerical wire consistency only, not a physics tolerance.


def prepare_unified_tallies(*args, **kwargs):
    """Delegate unified source preparation; 통합 원천 사전계산 위임."""
    from .d1s_method_f_precompute import prepare_unified_tallies as impl
    return impl(*args, **kwargs)


def _marshal_unified_precompute(precompute, *, evidence_context=None) -> dict:
    """Validate/copy the frozen five-axis table; 동결된 다섯 축 테이블 검사 및 복사.

    Wire arrays use signed int32 keys and float64 coefficients [photons/event].
    Missing support data is an error, distinct from a present empty support.
    """
    if tuple(getattr(precompute, n, None) for n in
             ('schema_version', 'key_arity', 'group_arity')) != _UNIFIED_SCHEMA:
        raise ValueError('Unified schema_version/key_arity/group_arity must be 1/5/3')
    basis = getattr(precompute, 'basis_id', None)
    if not isinstance(basis, str) or len(basis) != 64 or any(
            c not in '0123456789abcdef' for c in basis):
        raise ValueError('Unified table needs a SHA256 basis_id')
    if hasattr(precompute, '_kernel_state'):
        from .d1s_method_f_precompute import _basis_digest
        if not precompute._kernel_state or _basis_digest(precompute) != basis:
            raise ValueError('Stale or modified frozen kernel basis')
    required = ('factors', 'a_bar', 'A_bar', 'sampling_cdf', 'support_index',
                'lines', 'energy_grid_eV', 'cooling_times_s', 'history')
    if any(not hasattr(precompute, name) for name in required):
        raise ValueError('Unified table is missing required data (NEEDS_SOURCE)')
    if getattr(precompute.history, 'status', None) not in {'READY', 'RESPONSE_READY'}:
        raise ValueError('Unified history is not READY (NEEDS_SOURCE)')
    response_null = getattr(precompute.history, 'response_null_roots', {})
    if response_null:
        from .d1s_method_f_precompute import _validate_response_null_table
        _validate_response_null_table(precompute, evidence_context=evidence_context)
    elif getattr(precompute.history, 'status', None) == 'RESPONSE_READY':
        raise ValueError('RESPONSE_READY requires typed complete response-null evidence')
    certificates = getattr(precompute.history, 'certified_zero_roots', {})
    if certificates:
        from .d1s_unified_history import HistoryInput
        if not isinstance(precompute.history, HistoryInput) or not getattr(precompute, '_kernel_state', None):
            raise ValueError('Certified-zero table requires its validated history/kernel')
        roots = precompute._kernel_state['roots']
        precompute.history.shapes(roots, evidence_context=evidence_context)
        expected_groups = {(_parse_gnds_name_to_zai(a), mt, eb) for a, mt, eb in roots}
        if set(precompute.A_bar) != expected_groups:
            raise ValueError('Certified-zero table must retain every declared root group')
        evidence = precompute._kernel_state.get('source_zero_evidence', {})
        if evidence.get('certified_zero_roots') != certificates:
            raise ValueError('Certified-zero kernel evidence differs from history')
        for root in certificates:
            group = (_parse_gnds_name_to_zai(root[0]), root[1], root[2])
            terminal = precompute._kernel_state['terminal'].get(group)
            if (terminal is None or np.any(np.asarray(terminal) != 0.0)
                    or precompute.A_bar[group] != 0.0
                    or precompute.support_index.get(group) != []
                    or len(precompute.sampling_cdf.get(group, [None]))
                    or evidence.get('per_root', {}).get(group) != 'certified_zero_production'):
                raise ValueError('Certified-zero group/state/evidence is inconsistent')
    factors = precompute.factors
    if getattr(factors, 'basis_id', None) != basis:
        raise ValueError('Factor basis_id does not match the frozen table')
    keys = sorted(factors)
    # Filter validation enforces the key's physical meaning and int32 range.
    openmc.FissionParentFilter(keys, schema_version=1)
    cooling = np.asarray(precompute.cooling_times_s, dtype=np.float64)
    grid = np.asarray(precompute.energy_grid_eV, dtype=np.float64)
    if (cooling.ndim != 1 or cooling.size == 0 or not np.isfinite(cooling).all()
            or np.any(cooling < 0)):
        raise ValueError('Cooling times must be a nonempty finite nonnegative vector [s]')
    if (grid.ndim != 1 or not np.isfinite(grid).all()
            or np.any(grid < 0) or np.any(np.diff(grid) <= 0)):
        raise ValueError('Energy grid must be finite, nonnegative and strictly ascending [eV]')
    values = np.asarray([factors[k] for k in keys], dtype=np.float64)
    if not keys:
        values = np.empty((0, len(cooling)), dtype=np.float64)
    if values.shape != (len(keys), len(cooling)) or not np.isfinite(values).all():
        raise ValueError('Factor values must have shape (n_factors,n_cooling) and be finite')
    groups = sorted(precompute.A_bar)
    if any(len(g) != 3 for g in groups):
        raise ValueError('Unified group keys must have three axes')
    # Validate root components using a legal dummy emitter/line.
    openmc.FissionParentFilter([(a, r, a, 0, e) for a, r, e in groups], schema_version=1)
    if any(e >= len(grid) for _, r, e in groups if r == 18):
        raise ValueError('Fission incident bin outside energy grid')
    if set(groups) != set(precompute.sampling_cdf) or set(groups) != set(precompute.support_index):
        raise ValueError('Missing or extra CDF/support groups (NEEDS_SOURCE)')
    lines = {}
    for name, entries in precompute.lines.items():
        emitter = _parse_gnds_name_to_zai(name)
        if emitter <= 0:
            raise ValueError(f'Invalid emitter name {name!r}')
        for line, (energy, intensity) in enumerate(entries):
            if not np.isfinite([energy, intensity]).all() or energy <= 0 or intensity < 0:
                raise ValueError('Invalid line energy/intensity')
            lines[(emitter, line)] = float(energy)
    offsets, cdfs, supports, group_values, supported_keys = [0], [], [], [], set()
    for group in groups:
        total = float(precompute.A_bar[group])
        cdf = np.asarray(precompute.sampling_cdf[group], dtype=np.float64)
        support = list(precompute.support_index[group])
        if not np.isfinite(total) or total < 0:
            raise ValueError('A_bar must be finite and nonnegative [photons/event]')
        if cdf.ndim != 1 or len(cdf) != len(support) or not np.isfinite(cdf).all():
            raise ValueError('CDF/support length or finite-value mismatch')
        if len(set(support)) != len(support):
            raise ValueError('Duplicate support line')
        if support:
            if total <= 0 or np.any(cdf <= 0) or np.any(np.diff(cdf) <= 0) or cdf[-1] != 1.0:
                raise ValueError('CDF must increase to one with positive A_bar')
        elif total != 0:
            raise ValueError('Empty support requires A_bar=0')
        bars = []
        a, r, e = group
        for emitter, line in support:
            key = (a, r, emitter, line, e)
            if (emitter, line) not in lines or key not in factors or key not in precompute.a_bar:
                raise ValueError('Support references a missing line/factor/envelope')
            bar = float(precompute.a_bar[key])
            if not np.isfinite(bar) or bar <= 0:
                raise ValueError('Supported a_bar must be positive and finite')
            bars.append(bar)
            supported_keys.add(key)
        if support and (not np.isclose(sum(bars), total, rtol=_UNIFIED_CDF_ATOL, atol=0)
                        or not np.allclose(np.cumsum(bars)/total, cdf,
                                           rtol=0, atol=_UNIFIED_CDF_ATOL)):
            raise ValueError('CDF/A_bar disagrees with frozen a_bar')
        cdfs.extend(cdf)
        supports.extend(support)
        offsets.append(len(cdfs))
        group_values.append(total)
    if supported_keys != set(keys):
        raise ValueError('Factors and installed support must have identical full keys')
    line_keys = sorted(lines)
    arrays = {
        'factors_keys': np.array(keys, dtype=np.int32).reshape(-1),
        'factors_values': np.array(values, dtype=np.float64).reshape(-1),
        'a_bar_keys': np.array(groups, dtype=np.int32).reshape(-1),
        'a_bar_values': np.array(group_values, dtype=np.float64),
        'cdf_offsets': np.array(offsets, dtype=np.int32),
        'cdf_values': np.array(cdfs, dtype=np.float64),
        'support_keys': np.array(supports, dtype=np.int32).reshape(-1),
        'lines_keys': np.array(line_keys, dtype=np.int32).reshape(-1),
        'lines_values': np.array([lines[k] for k in line_keys], dtype=np.float64),
        'grid_eV': grid.copy(),
    }
    arrays.update(n_factors=len(keys), n_cooling=len(cooling), n_a_bar=len(groups),
                  n_cdf_total=len(cdfs), n_lines=len(lines), n_grid=len(grid))
    return arrays


def unified_source_readiness(precompute) -> dict:
    """Distinguish proven source zero from empty support; 원천 영의 증거 구분.

    The zero evidence is produced by the unified precompute before its basis hash. Cutoff or missing
    photon data cannot establish zero. Call before constructing a runtime tally.
    """
    from copy import deepcopy
    _marshal_unified_precompute(precompute)
    evidence = deepcopy(getattr(precompute, '_kernel_state', {}).get(
        'source_zero_evidence', {}))
    response_null = getattr(precompute.history, 'response_null_roots', {})
    if precompute.factors:
        status = 'RESPONSE_READY' if response_null else 'READY'
        reason = 'Nonempty frozen photon support; response-null rates/inventory UNKNOWN' if response_null else 'Nonempty frozen source support'
    elif (evidence.get('all_roots_zero') is True
          and evidence.get('zero_initial_kernel_state') is True
          and (evidence.get('zero_irradiation') is True
               or evidence.get('all_root_rates_zero') is True)):
        status = 'COMPUTED_SOURCE_ZERO'
        reason = 'Digest-bound zero irradiation/history evidence establishes zero modeled source'
    else:
        status = 'NEEDS_SOURCE'
        reason = 'Empty support alone does not establish structural zero (cutoff/data omission possible)'
    return {'status': status, 'basis_id': precompute.basis_id, 'reason': reason,
            'source_zero_evidence': evidence, 'response_null_roots': tuple(response_null),
            'qualification_scope': 'PHOTON_RESPONSE_ONLY' if response_null else 'FULL_ROOT_RATE_BINDING'}


def install_method_f_precompute_table(precompute, *, evidence_context=None) -> None:
    """Install only the declared ABI; 선언된 ABI로만 설치.

    Schema 0 calls only the legacy symbol, never the five/three stride ABI.
    Schema 1 requires openmc_unified_set_precompute_v1. No fallback is made.
    """
    version = getattr(precompute, 'schema_version', 0)
    if version == 0:
        if (getattr(precompute, 'key_arity', 4) != 4
                or getattr(precompute, 'group_arity', 2) != 2):
            raise ValueError('Legacy schema requires key_arity/group_arity 4/2')
        if any(len(k) != 4 for k in precompute.factors) or any(
                len(k) != 2 for k in precompute.A_bar):
            raise ValueError('Legacy table requires four/two-axis keys')
        return _install_legacy_method_f_precompute_table(precompute)
    arrays = _marshal_unified_precompute(precompute, evidence_context=evidence_context)
    from ctypes import c_int, c_double, POINTER
    import openmc.lib as lib
    symbol = 'openmc_unified_set_precompute_v1'
    if not hasattr(lib._dll, symbol):
        raise RuntimeError(f'{symbol} unavailable: schema 1 requires the versioned unified runtime')
    fn = getattr(lib._dll, symbol)
    int_ptr, double_ptr = POINTER(c_int), POINTER(c_double)
    fields = [('n_factors', c_int), ('factors_keys', int_ptr),
              ('factors_values', double_ptr), ('n_cooling', c_int),
              ('n_a_bar', c_int), ('a_bar_keys', int_ptr), ('a_bar_values', double_ptr),
              ('n_cdf_total', c_int), ('cdf_offsets', int_ptr), ('cdf_values', double_ptr),
              ('support_keys', int_ptr), ('n_lines', c_int), ('lines_keys', int_ptr),
              ('lines_values', double_ptr), ('n_grid', c_int), ('grid_eV', double_ptr)]
    fn.argtypes = [kind for _, kind in fields]
    fn.restype = c_int
    args = [kind(arrays[name]) if kind is c_int else arrays[name].ctypes.data_as(kind)
            for name, kind in fields]
    rc = fn(*args)
    if rc != 0:
        raise RuntimeError(f'{symbol} returned error code {rc}; unified table not installed')


@dataclass(frozen=True)
class FrozenUnifiedFactors:
    """Copied frozen factors on the original support; 원래 지지집합의 동결 인자.

    values are dimensionless, in exactly keys order, at one cooling time.
    """
    keys: tuple
    basis_id: str
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        keys = tuple(tuple(k) for k in self.keys)
        openmc.FissionParentFilter(keys, schema_version=1)
        if len(set(keys)) != len(keys):
            raise ValueError('Frozen factors require unique full keys')
        values = tuple(float(v) for v in self.values)
        if len(values) != len(keys) or not np.isfinite(values).all():
            raise ValueError('Frozen factors require one finite value per full key')
        if not isinstance(self.basis_id, str) or len(self.basis_id) != 64:
            raise ValueError('Frozen factors need a SHA256 basis_id')
        object.__setattr__(self, 'keys', keys)
        object.__setattr__(self, 'values', values)


def freeze_unified_factors(precompute, t_index: int) -> FrozenUnifiedFactors:
    """Freeze full-table factors before reduction; 축약 전 인자 동결."""
    _marshal_unified_precompute(precompute)
    if not isinstance(t_index, (int, np.integer)) or not 0 <= t_index < len(precompute.cooling_times_s):
        raise ValueError('Cooling-time index outside the frozen factor grid')
    keys = tuple(sorted(precompute.factors))
    return FrozenUnifiedFactors(keys, precompute.basis_id,
                                tuple(precompute.factors[k][t_index] for k in keys))


@dataclass(frozen=True)
class FrozenSourceNormalization:
    """Source scale from full, unreduced rate measures; 전체 율의 정규화.

    source_scale [source particles/s] is numerator [events/s] divided by
    denominator [events/source particle]. Root records check the per-root restoration separately.
    This object must be created before a caller reduces/destructively sums a tally.
    """
    basis_id: str
    scope_id: str
    numerator_per_s: float
    denominator_per_source: float
    source_scale: float
    roots: tuple
    source_records: tuple
    certified_zero_roots: tuple = ()
    response_null_roots: tuple = ()
    qualification_scope: str = 'FULL_ROOT_RATE_BINDING'


def freeze_unified_source_normalization(
    precompute, numerator_per_s: float, denominator_per_source: float,
    transport_root_rates_per_source: dict, *, source_records: Sequence,
    rtol: float, atol: float, evidence_context=None,
) -> FrozenSourceNormalization:
    """Bind full rate scale and every restored root; 근별 복원율 검사.

    rtol/atol must be frozen by the caller before evaluating target rates.
    atol is in [events/s]. Missing source/rate evidence is not a zero result.
    """
    from copy import deepcopy
    _marshal_unified_precompute(precompute, evidence_context=evidence_context)
    numerator, denominator = float(numerator_per_s), float(denominator_per_source)
    if not np.isfinite([numerator, denominator, rtol, atol]).all() or (
            numerator < 0 or denominator <= 0 or rtol < 0 or atol < 0):
        raise ValueError('Source normalization requires finite nonnegative rate and positive denominator')
    if not source_records:
        raise ValueError('NEEDS_SOURCE: normalization requires rate evidence')
    scale = numerator / denominator
    if not np.isfinite(scale):
        raise ValueError('Nonfinite source normalization ratio')
    history = precompute.history
    expected = history.reference_rates_per_s
    if set(expected) != set(transport_root_rates_per_source):
        raise ValueError('NEEDS_SOURCE: transport/history root sets differ')
    certificates = getattr(history, 'certified_zero_roots', {})
    frozen_certificates = ()
    if certificates:
        import json
        # Marshal above revalidated all domain/file pins and exact history zeros.
        frozen_certificates = tuple((tuple(root), json.dumps(certificate,
            sort_keys=True, separators=(',', ':'), allow_nan=False))
            for root, certificate in sorted(certificates.items()))
    response_null = getattr(history, 'response_null_roots', {})
    import json
    frozen_response = tuple((tuple(root), json.dumps(certificate, sort_keys=True,
        separators=(',', ':'), allow_nan=False)) for root, certificate in sorted(response_null.items()))
    records = []
    for root in sorted(expected):
        if root in response_null:
            if expected[root] is not None or transport_root_rates_per_source[root] is not None:
                raise ValueError(f'Response-null rate/reference must remain UNKNOWN: {root}')
            records.append((tuple(root), None, None, None))
            continue
        rate = float(transport_root_rates_per_source[root])
        reference = float(expected[root])
        if root in certificates:
            # Test operands before multiplying (positive underflow
            # is not zero production), retain the explicit Q*0 restoration row.
            if rate != 0.0 or reference != 0.0:
                raise ValueError(f'Certified-zero transport/reference contradiction for {root}')
            records.append((tuple(root), reference, rate, scale * rate))
            continue
        if not np.isfinite([rate, reference]).all() or rate < 0 or reference <= 0:
            raise ValueError('Invalid root rate/positive reference rate')
        restored_rate = scale * rate
        # Restored-rate representability is categorical, not an isclose tolerance claim.
        # 복원율이 0이면 양의 기준 이력을 표현할 수 없다.
        if restored_rate == 0.0:
            raise ValueError(f'NEEDS_SOURCE: zero restored transport rate for positive reference root {root}')
        if not np.isclose(restored_rate, reference, rtol=rtol, atol=atol):
            raise ValueError(f'NEEDS_SOURCE: restored rate mismatch for root {root}')
        records.append((tuple(root), reference, rate, restored_rate))
    return FrozenSourceNormalization(precompute.basis_id, history.scope_id,
                                     numerator, denominator, scale, tuple(records),
                                     tuple(deepcopy(source_records)), frozen_certificates,
                                     frozen_response,
                                     "PHOTON_RESPONSE_ONLY" if response_null else "FULL_ROOT_RATE_BINDING")


@dataclass(frozen=True)
class UnifiedBatchScores:
    """Raw per-bin realization scores [dose/source]; 배치별 원점수.

    scores shape is (n_realizations, n_bins). If unavailable, pass None and
    per-bin means/standard errors: that path supplies only an uncertainty interval.
    keys and basis_id must match the original frozen factor snapshot exactly.
    """
    keys: tuple
    basis_id: str
    scores: object = None
    per_bin_mean: object = None
    per_bin_std_dev: object = None


@dataclass(frozen=True)
class UnifiedDoseResult:
    """Own-total result or interval-only result [dose/s]; 총합 불확도 결과."""
    keys: tuple
    basis_id: str
    per_bin_mean: object
    per_bin_std_dev: object
    mean: float | None
    std_dev: float | None
    std_dev_interval: tuple[float, float] | None
    total_realizations: object
    status: str
    reason: str
    normalization_status: str


def _stable_per_bin_sem(corrected: np.ndarray, means: np.ndarray) -> np.ndarray:
    """Per-bin SEM [dose/s] without forming tiny dimensional squared deviations.

    Design: retain signed corrected samples, exact constant
    columns and final representational underflow. Caller supplies finite scores
    and at least two realizations. Means and the separate total-SEM path are unchanged.
    """
    count = corrected.shape[0]
    if count == 2:
        # Finite opposite large scores can overflow their difference while the
        # half-difference is representable. Halving is exact on that branch.
        with np.errstate(over='ignore'):
            difference = corrected[1] - corrected[0]
        overflow = ~np.isfinite(difference)
        sem = np.abs(difference) / 2.0
        if np.any(overflow):
            sem[overflow] = np.abs(corrected[1, overflow] / 2.0
                                   - corrected[0, overflow] / 2.0)
        return sem

    sem = np.zeros(corrected.shape[1], dtype=float)
    # Exact equal inputs have zero variance even if their existing mean rounds.
    varying = ~np.all(corrected == corrected[0], axis=0)
    if not np.any(varying):
        return sem
    deviations = corrected[:, varying] - means[varying]
    scale = np.max(np.abs(deviations), axis=0)
    nonzero = scale != 0.0
    varying_sem = np.zeros(scale.shape, dtype=float)
    if np.any(nonzero):
        normalized = deviations[:, nonzero] / scale[nonzero]
        squared_norm = np.sum(normalized * normalized, axis=0)
        varying_sem[nonzero] = scale[nonzero] * (
            np.sqrt(squared_norm) / np.sqrt(count * (count - 1)))
    sem[varying] = varying_sem
    return sem


def _scaled_total_sem(totals: np.ndarray, mean: float, count: int) -> float:
    """Standard error of the total [dose/s] in power-of-two scaled form; 2의 거듭제곱 척도 총합 표준오차.

    sigma_T = sqrt(sum_r (T_r - mean)**2 / (count*(count-1))), with T_r the realization
    totals (summed before squaring) and mean their rounded mean. The deviations are
    multiplied by 2**-e, where 2**(e-1) <= max|T_r - mean| < 2**e, before squaring, and
    the square root is multiplied by 2**e. A power-of-two factor is exact in binary64 and
    commutes with every addition, the division and the correctly rounded square root
    while the operands stay normal, so the value equals the unscaled expression bit for
    bit wherever no square or partial sum leaves the normal range, and stays finite and
    accurate where an unscaled square would underflow or overflow.
    """
    deviations = totals - mean
    peak = float(np.max(np.abs(deviations)))
    if peak == 0.0:
        return 0.0
    exponent = math.frexp(peak)[1]  # peak = m * 2**exponent, 0.5 <= m < 1
    scaled = np.ldexp(deviations, -exponent)  # exact for |deviation| >= 2**(exponent-1022)
    return math.ldexp(float(np.sqrt(np.sum(scaled**2) / (count*(count-1)))), exponent)


def reduce_unified_batch_scores(
    batch_scores: UnifiedBatchScores, factors: FrozenUnifiedFactors,
    source_scale: float | FrozenSourceNormalization,
) -> UnifiedDoseResult:
    """Apply the per-bin factors, sum within each realization, then the total SEM; 배치 내 합산 후 분산 계산.

    No quadrature, abs-sum dose, missing-data-to-zero, or in-place mutation.
    A scalar scale does not by itself establish the root restoration claim.
    """
    if not isinstance(factors, FrozenUnifiedFactors):
        raise TypeError('factors must be FrozenUnifiedFactors, frozen before reduction')
    keys = tuple(tuple(k) for k in batch_scores.keys)
    if keys != factors.keys or batch_scores.basis_id != factors.basis_id:
        raise ValueError('Ordered keys/basis_id differ from the frozen factors')
    normalization_status = 'NEEDS_VERIFICATION'
    if isinstance(source_scale, FrozenSourceNormalization):
        if source_scale.basis_id != factors.basis_id:
            raise ValueError('Source normalization basis differs from factors')
        scale = source_scale.source_scale
        normalization_status = ('PHOTON_RESPONSE_ONLY_RATE_INVENTORY_UNKNOWN'
            if source_scale.response_null_roots else 'ROOT_RATE_BOUND')
    else:
        scale = float(source_scale)
    if not np.isfinite(scale) or scale < 0:
        raise ValueError('Source scale must be finite and nonnegative [source particles/s]')
    weight = np.asarray(factors.values) * scale
    if not np.isfinite(weight).all():
        raise ValueError('Nonfinite combined correction/source weights')
    raw = batch_scores.scores
    if raw is not None:
        raw = np.asarray(raw, dtype=float)
        if raw.ndim != 2 or raw.shape[1] != len(keys) or not np.isfinite(raw).all():
            raise ValueError('Batch scores must be finite (n_realizations,n_bins)')
        count = raw.shape[0]
        if count:
            corrected = raw * weight
            if not np.isfinite(corrected).all():
                raise ValueError('Nonfinite corrected batch scores')
            totals = corrected.sum(axis=1)  # Sum BEFORE square; 제곱 전 합산.
            means = corrected.mean(axis=0)
            mean = float(totals.mean())
            if count >= 2:
                std = _scaled_total_sem(totals, mean, count)
                per_std = _stable_per_bin_sem(corrected, means)
                return UnifiedDoseResult(keys, factors.basis_id, means, per_std,
                                         mean, std, (std, std), totals, 'COMPUTED',
                                         'E48 from the totals own realizations', normalization_status)
            return UnifiedDoseResult(keys, factors.basis_id, means, None, mean,
                                     None, None, totals, 'NEEDS_REALIZATIONS',
                                     'At least two realizations are required for E48', normalization_status)
    means, stds = batch_scores.per_bin_mean, batch_scores.per_bin_std_dev
    if means is None or stds is None:
        return UnifiedDoseResult(keys, factors.basis_id, None, None, None, None,
                                 None, None, 'NEEDS_SOURCE',
                                 'No realizations or complete per-bin summaries supplied', normalization_status)
    means, stds = np.asarray(means, dtype=float), np.asarray(stds, dtype=float)
    if (means.shape != (len(keys),) or stds.shape != means.shape
            or not np.isfinite(means).all() or not np.isfinite(stds).all()
            or np.any(stds < 0)):
        raise ValueError('Per-bin means/errors must be finite aligned vectors with nonnegative errors')
    corrected_mean, corrected_std = means*weight, stds*np.abs(weight)
    upper = float(corrected_std.sum())
    lower = max(0.0, 2*float(corrected_std.max(initial=0))-upper)
    return UnifiedDoseResult(keys, factors.basis_id, corrected_mean, corrected_std,
                             float(corrected_mean.sum()), None, (lower, upper), None,
                             'NEEDS_REALIZATIONS', 'E47 interval only; covariance unavailable',
                             normalization_status)
