"""D1S-F Method F normalized fission-product inventory precompute

Developer: Sunghwan Yun
Institution: KAERI

The current support contract supersedes the historical absolute support text below:
relative_complete_positive_v1 selects against the complete positive measure;
explicit old a_min requires absolute_legacy_v1. CDFs use exact dyadic prefixes.
CRAM16 preserves finite signed output without a symmetric floor. Response-null
certificates qualify only the photon projection, not unknown rates/inventories.

This module performs the offline precompute of the per-fission normalized
inventory :math:`\\tilde{\\mathbf{N}}^{(\\alpha)}(E_q; t)` and the
per-(alpha, E_q, t_c) line coefficients
:math:`a_{K,L}^{(\\alpha)}(E_q; t_c) = \\lambda_K \\tilde{N}_K \\cdot I_{K,L}`
with the explicit
reference coefficient :math:`\\bar{a}_{K,L}^{(\\alpha)}(E_q) =
\\max_j a_{K,L}^{(\\alpha)}(E_q; t_{c,j})`, total
:math:`\\bar{A}^{(\\alpha)}(E_q) = \\sum_{K,L} \\bar{a}` and sampling CDF
:math:`p_{K,L|\\alpha}(E_q) = \\bar{a}/\\bar{A}`.

Architectural decisions
-----------------------
1. **Python-side precompute**. No C++ binary delta;
   the Method F binary is preserved.
2. **The precompute consumes the fission-yield API**:
   :func:`openmc.deplete.d1s_method_f_yields.get_fissionable_nuclides`,
   :func:`openmc.deplete.d1s_method_f_yields.load_fission_yields`,
   :func:`openmc.deplete.d1s_method_f_yields.interp_yields_linear_log`,
   :class:`openmc.deplete.d1s_method_f_yields.MissingFissionYieldError`.
3. **Augmented-matrix CRAM-16 IPF**, the route of ``prepare_fission_tallies`` (four-axis keys) —
   :class:`openmc.deplete.cram.Cram16Solver` computes
   :math:`\\exp(\\mathbf{M} \\cdot t) \\cdot \\mathbf{v}_0` on the augmented system

   .. math::

       \\frac{d}{dt}\\begin{bmatrix}\\tilde{\\mathbf{N}}\\\\ 1\\end{bmatrix}
       = \\begin{bmatrix}\\mathbf{A} & \\mathbf{Y}^{\\text{ind}}_\\alpha(E_q)\\\\
       \\mathbf{0}^T & 0\\end{bmatrix}
       \\begin{bmatrix}\\tilde{\\mathbf{N}}\\\\ 1\\end{bmatrix},\\quad
       \\tilde{\\mathbf{N}}(0)=\\mathbf{0}

   so that :math:`\\tilde{\\mathbf{N}}(t)` for any :math:`t` is obtained from a single
   ``Cram16Solver`` call (``prepare_unified_tallies`` uses CRAM48 and interval-arithmetic cooling).
4. **Sparse parent-key alignment with the FissionParentFilter**. The precompute output
   ``factors[(alpha_zai, K_zai, L_idx, E_b_idx)]`` (schema 0) is the exact key format
   consumed by :func:`openmc.deplete.d1s.apply_fission_yield_correction`
   for a four-axis filter, and ``prepare_unified_tallies`` keys ``factors`` by the runtime
   :class:`openmc.FissionParentFilter` five-axis key ``(α, r, K, L, E_b)`` (schema 1).
5. **No silent renormalization, no silent clipping, no silent zero-fill.**
   Negative yields propagate verbatim (the yield API returns raw chain values;
   the diagnostics module owns the δ_Y / δ_a clipping audit). Missing-yield
   support raises :class:`MissingFissionYieldError`. Support omission
   below ``a_min`` is **reported via diagnostics**, not silently
   discarded — the precompute table retains ONLY the supported subset
   in the sampling-CDF representation, while the full omission census
   (count + f_omit + B_omit-placeholder) is returned alongside.
6. **No branch correction** — the precompute applies no factor C; for a fission
   parent, ``A_bar`` is in photons per fission and the photon banking applies
   C = sigma_f/sigma_t for both table schemas. Branch-correction case detection lives in
   :mod:`openmc.deplete.d1s_method_f_audit`.
7. **No fission-collision photon banking** — the precompute
   table is the input to the photon banking; this module does NOT bank photons.
8. **Deterministic ordering**. Fissionable-parent iteration uses the
   ``(Z, A, m)`` sort of the yield API; product (K, L) iteration uses an explicit
   parent-then-product-then-line-index ordering so that the
   precompute output is bit-identical across MPI ranks (broadcast
   requirement).
9. **MPI broadcast**. When ``openmc.lib._dll`` is loaded (i.e. an
   in-process libopenmc.so is active and ``MPI.COMM_WORLD`` is real),
   the precompute is performed on rank 0 only and broadcast to all
   workers (MPI=4 default). When
   ``mpi4py`` is unavailable or ``COMM_WORLD.size == 1`` the broadcast
   reduces to a no-op.

Data product contract
---------------------
:func:`prepare_fission_tallies` returns a :class:`PrecomputeTable`
dataclass with the following auditable fields:

* ``parents`` : list of (Z, A, m)-sorted GNDS parent names
  (e.g. ``["U235", "U238", "Pu239"]``).
* ``energy_grid_eV`` : list of float — the precompute incident-energy
  grid in eV (default = the chain's NFY grid points; typically
  ``[0.0253, 5.0e5, 1.4e7]``).
* ``cooling_times_s`` : list of float — cooling times in seconds, in
  the order supplied by the caller; ``factors[...][j]`` indexes the
  j-th cooling time.
* ``products`` : per-parent ordered list of product nuclide names
  ``products[alpha] = [K_name_1, K_name_2, ...]``.
* ``lines`` : per-product ordered list of ``(E_line_eV, intensity)``
  tuples from the chain's decay-photon Discrete/Mixture distribution
  ``lines[K_name] = [(E_ℓ, I_{K,ℓ}), ...]``.
* ``factors`` : dict
  ``factors[(alpha_zai, K_zai, L_idx, E_b_idx)] = ndarray (n_cool,)``
  of per-cooling-time correction factor
  :math:`a_{K,L}^{(\\alpha)}(E_{b}; t_{c,j}) / \\bar{a}_{K,L}^{(\\alpha)}(E_b)`
  — direct input to :func:`openmc.deplete.d1s.apply_fission_yield_correction`.
* ``a_bar`` : dict
  ``a_bar[(alpha_zai, K_zai, L_idx, E_b_idx)] = float``
  — the reference coefficient :math:`\\bar{a}_{K,L}^{(\\alpha)}(E_q)` in
  [photons/fission] (banking input).
* ``A_bar`` : dict
  ``A_bar[(alpha_zai, E_b_idx)] = float``
  — the per-(parent, energy) total :math:`\\bar{A}^{(\\alpha)}(E_q)`
  in [photons/fission] (banking ``w_base`` factor input).
* ``sampling_cdf`` : dict
  ``sampling_cdf[(alpha_zai, E_b_idx)] = ndarray (n_supported,)`` of
  the cumulative :math:`\\sum_{(K,L) \\le i} p_{K,L|\\alpha}(E_q)`
  (banking sampling input).
* ``support_index`` : dict
  ``support_index[(alpha_zai, E_b_idx)] = list[(K_zai, L_idx)]``
  — ordered list of supported (K, L) bins enumerated by the sampling
  CDF; ``support_index[..][i] -> CDF position i``.
* ``diagnostics`` : :class:`PrecomputeDiagnostics` — per-(alpha, E_q)
  omission census (count of full-population (K,L), count of
  supported, omitted source-strength fraction f_omit, omitted
  response-weighted bound B_omit set to ``None`` placeholder until
  the diagnostics module supplies the dose-coefficient response proxy).
* ``provenance`` : :class:`PrecomputeProvenance` — chain-file path,
  fission-yield grid, a_min, run timestamp, mpi_rank0, deterministic
  random seed (= None; precompute is deterministic).

Hard prohibitions observed in this file
---------------------------------------
- No benchmark execution.
- No branch correction (the banking applies C = sigma_f/sigma_t).
- No fission photon banking. No SourceSite construction.
- No yield clipping. Negative yields propagate to the precompute
  table verbatim; the diagnostics module detects clipping needs.
- No silent renormalization. Sampling CDF normalization is over the
  EXPLICITLY supported set only, and the omitted fraction is reported.
- No Method D behavior change. No D1SF-OFF drift. No specification edit.
- No source revert / bypass / comment-out / MPI=1 fallback.

Notes
-----
- ``openmc.config['chain_file']`` must be configured for chain-photon-data
  access.
- Explicit-argument discipline: the CCFE-709 energy group and the
  per-parent nuclide list are passed explicitly.

한국어
------
정규화 inventory 사전계산 모듈: 정규화 inventory
:math:`\\tilde{\\mathbf{N}}(t)`, line 계수 :math:`a_{K,L}^{(\\alpha)}`,
reference :math:`\\bar{a}` 와 sampling CDF :math:`p_{K,L|\\alpha}`
를 사전계산. 핵분열 수율 API 와 FissionParentFilter 의 sparse
parent-key 자료구조를 모두 소비하며, photon banking 이 그대로 받아 쓸 수
있는 ``factors`` / ``a_bar`` / ``A_bar`` / ``sampling_cdf`` 사전을 산출.

- **Normalization 규약** : 분모 :math:`\\bar{a}_{K,L}` 는
  max-over-cooling 으로 명시적으로 산출하고 record 한다.
- **Support omission** : ``a_min`` 미만 (K,L) 은 sampling 분포에서
  명시적으로 제외하되, f_omit 와 B_omit-placeholder 는 진단으로 보존.
- **누락 yield**: ``MissingFissionYieldError`` 로 명시 보고.
  silent zero / silent substitution 금지.
- **Clipping**: 진단 placeholder 만 제공. 진단 모듈에서 δ_Y, δ_a 와 함께 처리.
- **Branch correction** : 본 모듈은 C 를 적용하지 않음 (C = sigma_f/sigma_t 는
  banking 이 적용). 분기보정 case 는 분기보정 감사에서 별도 검출.
- **Photon banking** : photon banking 의 책임. 본 모듈은 banking 안 함.
"""
# The unified API below is the production route.
# The historical module description above describes prepare_fission_tallies
# only; that CRAM16/4-axis entry is retained as an explicit regression route.
# pragma: F-side module (inventory precompute)

from __future__ import annotations

import time
from dataclasses import dataclass, field
from math import log
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

import numpy as np
import scipy.sparse as sp

import openmc

from .chain import Chain, _get_chain
from .cram import Cram16Solver, Cram48Solver
from .d1s_method_f_yields import (
    MissingFissionYieldError,
    get_fissionable_nuclides,
    interp_yields_linear_log,
    load_fission_yields,
)

if TYPE_CHECKING:
    from ..checkvalue import PathLike


__all__ = [
    "DEFAULT_A_MIN",
    "DEFAULT_RELATIVE_CUTOFF",
    "RELATIVE_SUPPORT_POLICY",
    "ABSOLUTE_SUPPORT_POLICY",
    "PrecomputeDiagnostics",
    "PrecomputeProvenance",
    "PrecomputeTable",
    "prepare_fission_tallies",
    "prepare_unified_tallies",
    "normalized_inventory_segment",
    "evaluate_correction_factors",
    "CorrectionFactors",
]


# -----------------------------------------------------------------------------
# Module-level constants
# -----------------------------------------------------------------------------


from ._d1s_numeric import (exact_cdf, select_support, RELATIVE_SUPPORT_POLICY,
    ABSOLUTE_SUPPORT_POLICY, DEFAULT_RELATIVE_CUTOFF, CDF_ALGORITHM)

# Historical absolute cutoff requires explicit absolute_legacy_v1 policy.
DEFAULT_A_MIN: float = 1.0e-15


# -----------------------------------------------------------------------------
# Data classes for the precompute output
# -----------------------------------------------------------------------------


@dataclass
class PrecomputeDiagnostics:
    """Per-(alpha, E_q) audit census of support omission.

    Attributes
    ----------
    n_lines_full : dict[(str, float), int]
        Count of (K, L) pairs enumerated BEFORE the a_min support cutoff
        for parent ``alpha_name`` at incident energy ``E_q_eV``.
    n_lines_supported : dict[(str, float), int]
        Count of (K, L) pairs retained AFTER the a_min support cutoff.
    f_omit_source : dict[(str, float), float]
        Source-strength-based omitted fraction
        :math:`f_{\\text{omit}}(E_q) = \\sum_{(K,L)\\notin\\mathcal{S}}
        \\bar{a}_{K,L} / \\sum_{(K,L)} \\bar{a}_{K,L}`
        (boxed equation; this module reports, the diagnostics module thresholds).
    b_omit_response : dict[(str, float), float | None]
        Response-weighted omitted bound
        :math:`B_{\\text{omit}}(E_q) = \\sum_{(K,L)\\notin\\mathcal{S}}
        \\bar{a}_{K,L}\\,\\tilde{G}_{K,L}`. This module sets this to
        ``None`` placeholder; the diagnostics module supplies the dose-coefficient
        response proxy ``G_tilde`` and finalizes.
    yield_clipping_placeholder : dict[(str, float), float | None]
        Placeholder for the δ_a yield-clipping audit metric. This module sets
        it to ``None``; the diagnostics module
        computes δ_Y and δ_a against pre-clip yields.
    n_negative_yields : dict[(str, float), int]
        Count of negative-valued independent yields encountered for
        ``alpha_name`` at ``E_q_eV`` (library-quality artifact diagnostic).
        This module propagates them verbatim — does NOT clip. The diagnostics
        module owns the clip-and-renormalize decision.
    missing_decay_photon_data : list[str]
        Product nuclide names for which
        :func:`openmc.data.decay_photon_energy` returned ``None`` (i.e.
        no decay-photon source recorded in the chain). Such products
        contribute zero to the line catalog but ARE preserved in the
        normalized inventory (their λN may feed daughters).
    stable_terminals_excluded : list[str]
        Product nuclide names with ``half_life = None`` (stable; λ = 0)
        — these contribute zero to the line source and are
        excluded from sampling support by construction.
    """

    n_lines_full: dict[tuple[str, float], int] = field(default_factory=dict)
    n_lines_supported: dict[tuple[str, float], int] = field(default_factory=dict)
    f_omit_source: dict[tuple[str, float], float] = field(default_factory=dict)
    b_omit_response: dict[tuple[str, float], float | None] = (
        field(default_factory=dict)
    )
    yield_clipping_placeholder: dict[tuple[str, float], float | None] = (
        field(default_factory=dict)
    )
    support_policy: dict = field(default_factory=dict)
    n_negative_yields: dict[tuple[str, float], int] = field(default_factory=dict)
    missing_decay_photon_data: list[str] = field(default_factory=list)
    stable_terminals_excluded: list[str] = field(default_factory=list)


@dataclass
class PrecomputeProvenance:
    """Provenance metadata for a Method F precompute table.

    Attributes
    ----------
    chain_file : str | None
        Resolved chain-file path or ``"<in-memory Chain>"`` sentinel
        if the caller supplied a Chain instance directly (test path).
    energy_grid_source : str
        Description of where the precompute energy grid came from
        (``"chain NFY grid"``, ``"caller-supplied"``).
    a_min : float or None
        Explicit historical dimensional cutoff; None under the relative policy.
    cram_solver : str
        Solver identifier (``"Cram16Solver"`` default).
    mpi_rank0 : bool
        Whether the present process is rank 0 of MPI.COMM_WORLD.
        Workers receive the broadcast table.
    t_irr_s : float
        Irradiation time in seconds.
    n_cooling_times : int
        Number of cooling-time points.
    n_parents : int
        Number of fissionable parents in the precompute.
    n_chain_nuclides : int
        Number of nuclides spanned by the chain decay graph.
    timestamp_utc : str
        ISO-8601 UTC timestamp of precompute construction (rank 0).
    determinism : str
        Always ``"deterministic"`` — precompute uses no random
        sampling.
    """

    chain_file: str | None = None
    energy_grid_source: str = "chain NFY grid"
    a_min: float | None = None
    support_policy: str = RELATIVE_SUPPORT_POLICY
    relative_cutoff: float = DEFAULT_RELATIVE_CUTOFF
    cdf_algorithm: str = CDF_ALGORITHM
    cram_solver: str = "Cram16Solver"
    mpi_rank0: bool = True
    t_irr_s: float = 0.0
    n_cooling_times: int = 0
    n_parents: int = 0
    n_chain_nuclides: int = 0
    timestamp_utc: str = ""
    determinism: str = "deterministic"


@dataclass
class PrecomputeTable:
    """Method F precompute output.

    See module docstring for the full data product contract. The two flat ``factors``
    and ``a_bar`` dicts use the (α_zai, K_zai, L_idx, E_b_idx) tuple key in a schema-0 table
    (``prepare_fission_tallies``) and (α_zai, reaction_mt, K_zai, L_idx, E_b_idx) in a
    schema-1 table (``prepare_unified_tallies``); each aligns exactly with the
    :class:`openmc.FissionParentFilter` Python wrapper bin format of the same schema
    and the :func:`openmc.deplete.d1s.apply_fission_yield_correction`
    consumer signature.

    Attributes
    ----------
    parents : list[str]
        Sorted (Z, A, m) order; from ``get_fissionable_nuclides``.
    energy_grid_eV : list[float]
        Per-parent incident-energy grid used by the precompute. Sorted
        ascending. The same grid is used across all parents (each
        parent's actual yield support may be a subset — out-of-support
        parents receive zero ``a`` at that grid point via the yield-API
        out-of-grid clamp).
    cooling_times_s : list[float]
        Cooling times in seconds, ``cooling_times_s[j] = t_{c,j}``.
    products : dict[str, list[str]]
        ``products[alpha_name]`` = product nuclide GNDS names visited
        for that parent (i.e. the union of FY products and chain
        descendants traversed by the Bateman decay matrix). Order is
        the chain's nuclide order (the filter ordering will overlay onto this
        via the FissionParentFilter bin specification at the user side).
    lines : dict[str, list[tuple[float, float]]]
        ``lines[K_name]`` = per-product decay-photon line list
        ``[(E_ℓ_eV, I_{K,ℓ}), ...]`` for the line index ``L``.
        Lines are sorted by ascending energy. Products without
        decay-photon data have an empty list.
    factors : dict[tuple[int, int, int, int] | tuple[int, int, int, int, int], np.ndarray]
        Direct input to :func:`openmc.deplete.d1s.apply_fission_yield_correction` —
        ``factors[(α_zai, K_zai, L_idx, E_b_idx)][j] =
        a_{K,L}^α(E_b; t_{c,j}) / ā_{K,L}^α(E_b)``. Dimensionless
        ratio; vector length = ``len(cooling_times_s)``. Schema-1 keys are
        (α_zai, reaction_mt, K_zai, L_idx, E_b_idx) in a ``CorrectionFactors`` with ``basis_id``.
    a_bar : dict[tuple[int, int, int, int] | tuple[int, int, int, int, int], float]
        Reference coefficient
        :math:`\\bar{a}_{K,L}^{(\\alpha)}(E_b)` in [photons/event]: per fission (schema 0; MT 18)
        or per activation event (other MT). Banking input. Same keys as ``factors``.
    A_bar : dict[tuple[int, int] | tuple[int, int, int], float]
        Per-(parent_zai, E_b_idx) total (schema 1: per (parent_zai, reaction_mt, E_b_idx))
        :math:`\\bar{A}^{(\\alpha)}(E_b)` in [photons/event], the event as for ``a_bar``;
        Banking ``w_base = w_n^eff * Ā^α`` input.
    sampling_cdf : dict[tuple[int, int] | tuple[int, int, int], np.ndarray]
        Cumulative sum of ``p_{K,L|α}(E_b) = ā_{K,L}^α / Ā^α`` over the supported (K, L)
        bins for ``(α_zai, E_b_idx)`` (schema 1: ``(α_zai, reaction_mt, E_b_idx)``). Last
        entry equals 1.0 (modulo round-off). Banking sampling input.
    support_index : dict[tuple[int, int] | tuple[int, int, int], list[tuple[int, int]]]
        ``support_index[(α_zai, E_b_idx)][i] = (K_zai, L_idx)`` — the
        (K, L) tuple corresponding to CDF position ``i``. Same order
        as ``sampling_cdf``; schema-1 keys are ``(α_zai, reaction_mt, E_b_idx)``.
    diagnostics : PrecomputeDiagnostics
    provenance : PrecomputeProvenance
    """

    parents: list[str] = field(default_factory=list)
    energy_grid_eV: list[float] = field(default_factory=list)
    cooling_times_s: list[float] = field(default_factory=list)
    products: dict[str, list[str]] = field(default_factory=dict)
    lines: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    factors: dict[tuple[int, int, int, int], np.ndarray] = (
        field(default_factory=dict)
    )
    a_bar: dict[tuple[int, int, int, int], float] = field(default_factory=dict)
    A_bar: dict[tuple[int, int], float] = field(default_factory=dict)
    sampling_cdf: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    support_index: dict[tuple[int, int], list[tuple[int, int]]] = (
        field(default_factory=dict)
    )
    diagnostics: PrecomputeDiagnostics = field(default_factory=PrecomputeDiagnostics)
    provenance: PrecomputeProvenance = field(default_factory=PrecomputeProvenance)
    # Schema zero is the explicit legacy 4/2-key regression route.
    schema_version: int = 0
    key_arity: int = 4
    group_arity: int = 2
    history: object = None
    basis_id: str = ""
    _kernel_state: dict = field(default_factory=dict, repr=False)


# -----------------------------------------------------------------------------
# Internal helpers — Bateman matrix construction
# -----------------------------------------------------------------------------


def _build_decay_matrix(
    chain: Chain,
) -> tuple[sp.csr_matrix, list[str], dict[str, int]]:
    """Construct the chain-wide Bateman decay matrix :math:`\\mathbf{A}`.

    Builds the sparse matrix :math:`\\mathbf{A}` such that the decay-only
    ODE for the inventory vector reads
    :math:`d\\mathbf{N}/dt = \\mathbf{A}\\,\\mathbf{N}` with
    :math:`A_{kk} = -\\lambda_k` and :math:`A_{kj} = b_{j\\to k}\\,\\lambda_j`.

    The matrix spans ALL chain nuclides — fissionable parents AND
    fission-product / descendant nuclides — so that the source vector
    :math:`\\mathbf{Y}^{\\text{ind}}_\\alpha(E_q)` can be embedded into
    the full basis (full-decay-graph embedding).

    Stable nuclides (``half_life is None``) have :math:`\\lambda_k = 0`
    and contribute zero source — but they are still
    inventoried by the matrix (they accumulate as chain-feed
    terminals).

    Delayed-neutron daughter feed is included:
    the chain's stored branching ratios already account for delayed-
    neutron channels via the ``DecayTuple`` ``target`` field; this module reads
    those branchings verbatim.

    Parameters
    ----------
    chain : openmc.deplete.Chain
        Loaded depletion chain (read-only).

    Returns
    -------
    A : scipy.sparse.csr_matrix
        Bateman matrix in s\\ :sup:`-1` units; shape ``(N, N)`` where
        ``N = len(chain.nuclides)``.
    chain_nuclide_names : list[str]
        Ordered nuclide names matching the row/column indexing of
        ``A`` (chain insertion order).
    nuclide_index : dict[str, int]
        Reverse map ``name -> chain row/column index``.

    한국어
    ------
    chain 전역 Bateman 행렬 :math:`\\mathbf{A}` 를 sparse 로 구성.
    대각 항: :math:`-\\lambda_k`, 비대각 항: :math:`b_{j\\to k}\\,\\lambda_j`
    (parent branching 명시). 안정 핵종(half_life None)은 :math:`\\lambda=0`
    으로 두어 chain feed 누적은 가능하나 decay source 는 0.
    """
    chain_nuclide_names: list[str] = [nuc.name for nuc in chain.nuclides]
    nuclide_index: dict[str, int] = {
        name: idx for idx, name in enumerate(chain_nuclide_names)
    }
    n = len(chain_nuclide_names)

    # Build COO triplets then convert to CSR. Stable nuclides contribute
    # neither diagonal nor off-diagonal terms (λ = 0).
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    for j, parent in enumerate(chain.nuclides):
        if parent.half_life is None:
            # Stable terminus — λ_j = 0.
            continue
        lam_j = log(2.0) / parent.half_life
        # Diagonal: -λ_j
        rows.append(j)
        cols.append(j)
        data.append(-lam_j)
        # Off-diagonal: +b_{j->k} λ_j  for each decay daughter k
        for mode in parent.decay_modes:
            target_name = mode.target
            if target_name is None:
                continue  # SF / decay-to-vacuum; no daughter accumulation
            k = nuclide_index.get(target_name)
            if k is None:
                # Daughter not in chain (chain-truncation artifact);
                # treat as out-of-graph terminus — do not add a row.
                continue
            rows.append(k)
            cols.append(j)
            data.append(mode.branching_ratio * lam_j)

    A = sp.csr_matrix(
        (data, (rows, cols)), shape=(n, n), dtype=np.float64
    )
    return A, chain_nuclide_names, nuclide_index


# -----------------------------------------------------------------------------
# Internal helpers — Normalized inventory via augmented-matrix CRAM-16
# -----------------------------------------------------------------------------


def _cram16_normalized_inventory(
    A: sp.csr_matrix,
    Y_source: np.ndarray,
    t_eval: float,
) -> np.ndarray:
    """Compute :math:`\\tilde{\\mathbf{N}}(t)` via augmented-matrix CRAM-16.

    Solves the normalized Bateman ODE

    .. math::

        \\frac{d\\tilde{\\mathbf{N}}}{dt}
        = \\mathbf{Y}^{\\text{ind}}_\\alpha(E_q)
        + \\mathbf{A}\\,\\tilde{\\mathbf{N}},\\quad
        \\tilde{\\mathbf{N}}(0) = \\mathbf{0}

    using the augmented-matrix exponential trick:

    .. math::

        \\frac{d}{dt}\\begin{bmatrix}\\tilde{\\mathbf{N}}\\\\ 1\\end{bmatrix}
        = \\begin{bmatrix}\\mathbf{A} & \\mathbf{Y}\\\\
        \\mathbf{0}^T & 0\\end{bmatrix}
        \\begin{bmatrix}\\tilde{\\mathbf{N}}\\\\ 1\\end{bmatrix}

    so that :math:`[\\tilde{\\mathbf{N}}(t); 1]^T = \\exp(\\mathbf{M}\\,t)
    \\cdot [\\mathbf{0}; 1]^T` and a single
    :class:`openmc.deplete.cram.Cram16Solver` call delivers the result.

    Units: ``Y_source`` is in [nuclei/fission]; A is in [s⁻¹];
    therefore ``Ñ`` is in [nuclei·s/fission].

    Parameters
    ----------
    A : scipy.sparse.csr_matrix
        Bateman matrix from :func:`_build_decay_matrix`. Shape ``(N, N)``.
    Y_source : np.ndarray
        Independent fission-yield source vector
        :math:`\\mathbf{Y}^{\\text{ind}}_\\alpha(E_q)` projected onto
        the chain nuclide basis. Shape ``(N,)``, units [nuclei/fission].
    t_eval : float
        Evaluation time in [s]. Must be ≥ 0.

    Returns
    -------
    np.ndarray
        Normalized inventory :math:`\\tilde{\\mathbf{N}}(t_{\\text{eval}})`
        in [nuclei·s/fission]. Shape ``(N,)``.

    한국어
    ------
    증강(augmented) 행렬 지수 기법 + Cram16Solver 로
    정규화 inventory 직접 계산. ``r_f = 1`` 로 둠 — 결과 단위는
    nuclei·s/fission.
    """
    if t_eval < 0.0:
        raise ValueError(
            f"t_eval must be non-negative; got {t_eval} s."
        )
    n = A.shape[0]
    if Y_source.shape != (n,):
        raise ValueError(
            f"Y_source shape {Y_source.shape} disagrees with matrix size "
            f"({n}, {n})."
        )

    if t_eval == 0.0:
        return np.zeros(n, dtype=np.float64)

    # Build augmented (N+1, N+1) matrix M = [[A, Y], [0, 0]] and apply
    # Cram16Solver to evaluate exp(M * t_eval) @ v0 with v0 = [0; 1].
    # The (N+1)-th component of the augmented state stays at 1 (since
    # the last row of M is zero), so M.dot(v0) is well defined and the
    # solver converges in the same way as for a pure-decay matrix.
    # Implementation: build a COO matrix preserving A's nonzeros + the
    # Y column at index N.
    A_coo = A.tocoo()
    rows = np.concatenate(
        [A_coo.row, np.arange(n)]
    )
    cols = np.concatenate(
        [A_coo.col, np.full(n, n, dtype=np.int64)]
    )
    vals = np.concatenate(
        [A_coo.data, Y_source.astype(np.float64)]
    )
    M = sp.coo_matrix(
        (vals, (rows, cols)), shape=(n + 1, n + 1), dtype=np.float64
    ).tocsr()

    v0 = np.zeros(n + 1, dtype=np.float64)
    v0[n] = 1.0

    # Cram16Solver(A, n0, dt) returns exp(A*dt) @ n0
    v_t = Cram16Solver(M, v0, t_eval)
    # Preserve finite signed output; magnitude cannot identify noise.
    Nt = np.asarray(v_t[:n].real, dtype=np.float64)
    if not np.all(np.isfinite(Nt)):
        raise ValueError("Nonfinite CRAM16 irradiation inventory")
    return Nt


# -----------------------------------------------------------------------------
# Internal helpers — Line-coefficient assembly + decay-photon catalog
# -----------------------------------------------------------------------------


def _extract_line_catalog(
    chain: Chain,
    chain_nuclide_names: Sequence[str],
    diagnostics: PrecomputeDiagnostics,
    *, use_chain_sources: bool = False,
) -> tuple[dict[str, list[tuple[float, float]]], dict[str, float | None]]:
    """Extract the per-nuclide decay-photon line catalog from the chain.

    For each chain nuclide :math:`k`, query the
    :func:`openmc.data.decay_photon_energy` (decay-photon convention)
    and unpack to a list of ``(E_ℓ, I_{k,ℓ})`` tuples in
    [(eV, photons/decay)]. Mixture distributions are handled by
    decomposing into their Discrete components.

    Side effects: populates ``diagnostics.missing_decay_photon_data``
    and ``diagnostics.stable_terminals_excluded``.

    Parameters
    ----------
    chain : Chain
        Loaded chain (read-only).
    chain_nuclide_names : Sequence[str]
        Ordered nuclide names (chain row order).
    diagnostics : PrecomputeDiagnostics
        Mutable diagnostics object — updated in place.

    Returns
    -------
    lines : dict[str, list[tuple[float, float]]]
        ``lines[k_name]`` = sorted-by-energy line list. Empty list if
        nuclide has no decay-photon data.
    half_lives : dict[str, float | None]
        ``half_lives[k_name]`` = half-life in [s], or ``None`` for
        stable terminals.

    한국어
    ------
    chain 내 각 핵종의 :math:`I_{k,\\ell}` 라인 카탈로그를 추출.
    Mixture 분포는 Discrete 성분으로 분해. half_life None 인 핵종은
    안정 종말로 분류 (source 제외). decay_photon_energy 가
    None 인 핵종은 missing_decay_photon_data 로 기록.
    """
    lines: dict[str, list[tuple[float, float]]] = {}
    half_lives: dict[str, float | None] = {}

    # Build chain_by_name lookup once
    chain_by_name = {nuc.name: nuc for nuc in chain.nuclides}

    for name in chain_nuclide_names:
        nuc = chain_by_name[name]
        half_lives[name] = nuc.half_life
        if nuc.half_life is None:
            diagnostics.stable_terminals_excluded.append(name)
            lines[name] = []
            continue

        # Unified source provenance follows the supplied chain, not a
        # potentially different global decay-photon cache. Legacy unchanged.
        photon_dist = (nuc.sources.get("photon") if use_chain_sources
                       else openmc.data.decay_photon_energy(name))
        if photon_dist is None:
            diagnostics.missing_decay_photon_data.append(name)
            lines[name] = []
            continue

        # Decompose into (E, I) pairs. Discrete is the simple case;
        # Mixture aggregates multiple sub-distributions (line + atomic
        # relaxation + annihilation, per the decay-photon convention).
        per_nuc: list[tuple[float, float]] = []
        _accumulate_discrete_components(photon_dist, per_nuc)
        # UNIT FIX (a_KL extra-lambda defect).
        # openmc.data.decay_photon_energy() returns the per-ATOM emission-RATE
        # spectrum: intensities are [Bq/atom] = lambda_K * I_KL^decay (OpenMC
        # 0.15.3 docstring), NOT photons/decay. The specification (I_{k,l} table,
        # photons/decay) and the downstream coefficient
        #     a_KL = lambda_K * Ntilde_K * I_KL
        # require I_KL in photons/DECAY. Convert here by dividing by lambda_K so
        # the stored line intensity is photons/decay and a_KL carries exactly one
        # lambda_K (not lambda_K^2, which suppressed intermediate-lived FPs such
        # as Zr95/Nb95/Ce144 and over-weighted Rh106/Ba137m). Stored unit:
        # I_KL = photons/decay -> a_KL = photons/fission.
        lam_K = log(2.0) / nuc.half_life  # half_life is not None here (seconds)
        per_nuc = [(E_l, I_l / lam_K) for (E_l, I_l) in per_nuc]
        per_nuc.sort(key=lambda pair: pair[0])
        lines[name] = per_nuc

    return lines, half_lives


def _accumulate_discrete_components(
    dist: openmc.stats.Univariate,
    out: list[tuple[float, float]],
    *, weight: float = 1.0,
) -> None:
    """Walk a Univariate distribution; append (E, I) pairs from any Discrete sub-dists.

    Decay-photon distributions in OpenMC are usually
    :class:`openmc.stats.Discrete` for line spectra; some β⁺ emitters or
    nuclides with continuum components may appear as
    :class:`openmc.stats.Mixture`. Continuum (e.g. Tabular) components
    do not represent discrete lines and are NOT decomposed into pseudo-
    lines here — they appear as zero-line contribution. The
    decay-photon convention is line-based (discrete γ + IC X-ray
    + pre-baked 511 keV); continuous bremsstrahlung is OUT of scope
    (transport-physics responsibility).

    Parameters
    ----------
    dist : openmc.stats.Univariate
        Univariate distribution to decompose.
    out : list[tuple[float, float]]
        Mutable accumulator with energy [eV] and the input intensity units.
    weight : float
        Product of enclosing Mixture weights (dimensionless). No total
        renormalization is applied; zero-weight lines retain zero intensity.
    """
    # Local import to avoid a hard module-import-time dependency on
    # openmc.stats (the module-level openmc import covers it, but
    # named-class access is cleaner here)
    Discrete = openmc.stats.Discrete
    Mixture = openmc.stats.Mixture

    if isinstance(dist, Discrete):
        # Discrete.x has length N lines; Discrete.p has matching intensities
        xs = np.asarray(dist.x, dtype=np.float64)
        ps = np.asarray(dist.p, dtype=np.float64)
        for E, I in zip(xs, ps):
            out.append((float(E), float(weight * I)))
    elif isinstance(dist, Mixture):
        # Match Mixture.integral(): each child intensity is multiplied by
        # its external weight, including every enclosing level and zero.
        # Discrete.p remains absolute; continuum handling below is unchanged.
        for probability, sub in zip(dist.probability, dist.distribution):
            _accumulate_discrete_components(
                sub, out, weight=weight * float(probability))
    else:
        # Continuum (Tabular, Maxwell, ...) — skipped by the decay-photon convention
        # (bremsstrahlung continuum is transport-physics scope).
        return


# -----------------------------------------------------------------------------
# Internal helpers — Zai-tuple encoding for FissionParentFilter alignment
# -----------------------------------------------------------------------------


def _zai_tuple(name: str) -> int:
    """Return ZAI (1000*Z + A) * 10 + m encoding for tuple keys.

    This is the encoding used by :class:`openmc.FissionParentFilter`
    for the ``α_zai`` and ``K_zai`` tuple components.
    Metastable states differ in the trailing ``m`` digit (e.g.
    ``Cs137`` = 551370, ``Cs137_m1`` = 551371).

    The convention matches the existing OpenMC ZAI encoding used by
    :class:`openmc.deplete.ChainStepFilter` (Method D) — a 7-digit
    decimal integer.

    Parameters
    ----------
    name : str
        Nuclide GNDS name (e.g. ``"U235"``, ``"Cs137_m1"``).

    Returns
    -------
    int
        ZAI-encoded identifier.
    """
    Z, A, m = openmc.data.zam(name)
    return Z * 10000 + A * 10 + m


# -----------------------------------------------------------------------------
# Internal helpers — Embed yield vector onto chain basis
# -----------------------------------------------------------------------------


def _embed_yield_vector(
    yields_at_E: Mapping[str, float],
    nuclide_index: Mapping[str, int],
    n_chain: int,
    diagnostics_key: tuple[str, float],
    diagnostics: PrecomputeDiagnostics,
) -> np.ndarray:
    """Project a parent's (product -> yield) map onto the full chain basis.

    Products that appear in the FY library but NOT in the chain
    decay graph are silently dropped (chain truncation artifact).
    Products that appear in the chain but not in the FY library
    receive zero. Negative yields propagate verbatim and the count is
    recorded in diagnostics (non-negativity audit; the diagnostics module
    owns the clip-and-renormalize policy).

    Parameters
    ----------
    yields_at_E : Mapping[str, float]
        Per-product yields :math:`Y^{\\text{ind}}_{\\alpha,m}(E_q)` in
        [nuclei/fission].
    nuclide_index : Mapping[str, int]
        Chain ``name -> row index`` map.
    n_chain : int
        Chain dimension.
    diagnostics_key : (str, float)
        ``(alpha_name, E_q_eV)`` key for diagnostics accumulation.
    diagnostics : PrecomputeDiagnostics
        Mutable; ``n_negative_yields[diagnostics_key]`` is updated.

    Returns
    -------
    np.ndarray
        Embedded vector shape ``(n_chain,)``.
    """
    Y = np.zeros(n_chain, dtype=np.float64)
    n_neg = 0
    for product, val in yields_at_E.items():
        idx = nuclide_index.get(product)
        if idx is None:
            continue  # chain-truncation; product outside graph
        v = float(val)
        if v < 0.0:
            n_neg += 1
        Y[idx] = v
    if n_neg > 0:
        diagnostics.n_negative_yields[diagnostics_key] = (
            diagnostics.n_negative_yields.get(diagnostics_key, 0) + n_neg
        )
    return Y


# -----------------------------------------------------------------------------
# Internal helpers — MPI broadcast
# -----------------------------------------------------------------------------


def _maybe_broadcast(
    table: PrecomputeTable,
) -> PrecomputeTable:
    """Broadcast the precompute table from rank 0 to all MPI workers.

    With MPI=4 by default (no `-np 1`
    fallback), Method F precompute runs once on rank 0 and is
    broadcast to workers. If ``mpi4py`` is unavailable or
    ``COMM_WORLD.size == 1`` (serial mode acceptable for unit testing),
    this is a no-op.

    Parameters
    ----------
    table : PrecomputeTable
        The rank-0-computed table.

    Returns
    -------
    PrecomputeTable
        The same table on rank 0; the broadcast-received table on
        workers.

    한국어
    ------
    rank 0 에서만 사전계산을 실행하고 workers 로 broadcast.
    mpi4py 미설치 또는 단일 rank 환경에서는 그대로 반환 (테스트 호환).
    """
    try:
        from mpi4py import MPI
    except ImportError:
        return table

    comm = MPI.COMM_WORLD
    if comm.size <= 1:
        return table

    if comm.rank == 0:
        payload = table
    else:
        payload = None
    payload = comm.bcast(payload, root=0)
    if comm.rank != 0:
        # Update provenance to reflect worker reception
        payload.provenance = PrecomputeProvenance(
            chain_file=payload.provenance.chain_file,
            energy_grid_source=payload.provenance.energy_grid_source,
            a_min=payload.provenance.a_min,
            support_policy=payload.provenance.support_policy,
            relative_cutoff=payload.provenance.relative_cutoff,
            cdf_algorithm=payload.provenance.cdf_algorithm,
            cram_solver=payload.provenance.cram_solver,
            mpi_rank0=False,
            t_irr_s=payload.provenance.t_irr_s,
            n_cooling_times=payload.provenance.n_cooling_times,
            n_parents=payload.provenance.n_parents,
            n_chain_nuclides=payload.provenance.n_chain_nuclides,
            timestamp_utc=payload.provenance.timestamp_utc,
            determinism=payload.provenance.determinism,
        )
    return payload


# -----------------------------------------------------------------------------
# Public API — Top-level precompute entry point
# -----------------------------------------------------------------------------


def prepare_fission_tallies(
    model: "openmc.Model | None" = None,
    t_irr: float = 0.0,
    cooling_times: Sequence[float] = (),
    *,
    parents: Sequence[str] | None = None,
    energy_grid_eV: Sequence[float] | None = None,
    chain_file: "PathLike | Chain | None" = None,
    a_min: float | None = None,
    support_policy: str = RELATIVE_SUPPORT_POLICY,
    relative_cutoff: float = DEFAULT_RELATIVE_CUTOFF,
    broadcast: bool = True,
) -> PrecomputeTable:
    """Normalized fission-product inventory precompute (Method F).

    Current support is relative_complete_positive_v1. Explicit historical
    a_min requires absolute_legacy_v1; the pseudocode below is historical.

    Implements the precompute pseudocode in Python:

    .. code-block:: text

        For alpha in fissionable_nuclides:                       # yield API
          For E_q in energy_grid:                                # default = chain NFY grid
            1. Y_α^ind(E_q) embedded on chain basis              # yields
            2. A = decay matrix (chain-wide; branching explicit) # _build_decay_matrix
            3. Ñ(t_irr + t_{c,j}) via augmented-matrix CRAM-16   # _cram16_normalized_inventory
            4. R_K^α(E_q, t_{c,j}) = λ_K · Ñ_K(t_irr + t_{c,j})
            5. a_{K,L}^α(E_q, t_{c,j}) = R_K · I_{K,L}           # decay-photon catalog
            6. ā_{K,L}^α(E_q) = max_j a_{K,L}^α(E_q, t_{c,j})    # reference coefficient
            7. Support cutoff: drop (K,L) with ā ≤ a_min          # support omission
            8. Ā^α(E_q) = Σ ā;  p_{K,L|α}(E_q) = ā/Ā             # sampling CDF
            9. CDF + diagnostics: f_omit, B_omit-placeholder,
               n_negative_yields, missing_decay_photon_data
        MPI-broadcast precompute table.                          # _maybe_broadcast

    Inputs
    ------
    model : openmc.Model or None
        Used to identify which fissionable parents are present in the
        model materials (via ``get_fissionable_nuclides``). If
        ``None``, the caller MUST supply an explicit ``parents`` list.
    t_irr : float
        Irradiation time in [s]. Must be ≥ 0. ``t_irr = 0`` is the
        degenerate case (no fission accumulation; all line coefficients
        zero) and is supported as an explicit test path for the
        limit-condition validation.
    cooling_times : sequence of float
        Cooling times :math:`\\{t_{c,j}\\}_j` in [s]. Must contain ≥ 1
        entry; each entry ≥ 0. Order is preserved (factors[..][j] uses
        this order).

    Optional keyword arguments
    --------------------------
    parents : sequence of str or None
        Explicit parent override. If ``None`` and ``model`` given, the
        ``get_fissionable_nuclides`` result is used. If ``None`` and
        ``model is None``, raises ``ValueError``.
    energy_grid_eV : sequence of float or None
        Incident-energy grid :math:`\\{E_q\\}` in [eV] for the
        precompute. If ``None``, the chain's NFY grid (e.g.
        ``[0.0253, 5e5, 1.4e7]``) is used. The grid must be common to
        all parents; per-parent NFY-grid heterogeneity (e.g. U-238
        having no thermal entry) is handled by the yield-API out-of-grid
        clamp inside :func:`interp_yields_linear_log`.
    chain_file : PathLike, Chain, or None
        Same semantics as :func:`_get_chain` (defaults to
        ``openmc.config['chain_file']``).
    a_min : float
        Numerical support cutoff (default ``DEFAULT_A_MIN = 1e-15``
        photons/fission, step 7 of the pseudocode).
    broadcast : bool
        If True (default), broadcast the rank-0 table to all MPI
        workers. Tests can disable.

    Returns
    -------
    PrecomputeTable
        See module docstring for the full contract.

    Raises
    ------
    ValueError
        On invalid inputs (empty cooling_times, negative t_irr,
        ``model is None and parents is None``, empty ``parents``,
        ``a_min < 0``).
    MissingFissionYieldError
        If any requested parent has no FY data in the chain
        (propagated from ``load_fission_yields``).
    openmc.exceptions.DataError
        If no chain is configured and ``chain_file is None`` and
        ``openmc.config['chain_file']`` is unset (propagated from
        :func:`_get_chain`; also a precondition for
        :func:`openmc.data.decay_photon_energy`).

    한국어
    ------
    사전계산 의사코드를 그대로 따라 ``factors``, ``a_bar``, ``A_bar``,
    ``sampling_cdf``, ``diagnostics``, ``provenance`` 를 채운
    :class:`PrecomputeTable` 반환. 수율 API + FissionParentFilter sparse parent-key
    형식과 정합. silent normalization / clipping 없음. branch correction
    (C) 미포함. photon banking 없음.
    """
    # ---- Input validation ---------------------------------------------------
    select_support({}, policy=support_policy, relative_cutoff=relative_cutoff, a_min=a_min)
    if t_irr < 0.0:
        raise ValueError(f"t_irr must be non-negative; got {t_irr} s.")
    cooling_list = [float(t) for t in cooling_times]
    if not cooling_list:
        raise ValueError(
            "cooling_times must contain at least one entry; got empty "
            "sequence."
        )
    if any(t < 0.0 for t in cooling_list):
        raise ValueError(
            f"All cooling_times must be non-negative; got {cooling_list}."
        )

    if model is None and parents is None:
        raise ValueError(
            "Either `model` or explicit `parents` must be supplied. "
            "Pass `parents=['U235', ...]` to bypass model inspection."
        )

    chain = _get_chain(chain_file)

    # ---- Identify parents (yield API) ---------------------------------------
    if parents is None:
        # Delegate to the yield API; returns (Z, A, m)-sorted list
        parent_list = get_fissionable_nuclides(
            model, chain_file=chain
        )
    else:
        parent_list = list(parents)
    if not parent_list:
        raise ValueError(
            "No fissionable parents identified. Either the model has "
            "no fissionable materials or the chain lacks FY data for "
            "any present nuclide."
        )

    # ---- Load yields for the requested parents (yield API) ------------------
    yields_by_parent = load_fission_yields(
        chain_file=chain, parents=parent_list,
    )

    # ---- Resolve the per-precompute energy grid ----------------------------
    if energy_grid_eV is None:
        # Use the chain's NFY grid. Each parent may have a different
        # native grid; we take the UNION (sorted) and rely on the
        # interp_yields_linear_log's out-of-grid clamp for parents
        # whose grid does not cover every point.
        grid_set: set[float] = set()
        for ydict in yields_by_parent.values():
            grid_set.update(ydict.keys())
        if not grid_set:
            raise ValueError(
                "Empty fission-yield energy grid — chain has no NFY "
                "data on any requested parent."
            )
        grid_list = sorted(float(e) for e in grid_set)
        grid_source = "chain NFY grid (union over parents)"
    else:
        grid_list = sorted(float(e) for e in energy_grid_eV)
        if any(e <= 0.0 for e in grid_list):
            raise ValueError(
                f"All energy_grid_eV entries must be > 0 (log-space "
                f"interpolation); got {grid_list}."
            )
        grid_source = "caller-supplied"

    # ---- Build chain-wide decay matrix --------------------------------------
    A, chain_nuclide_names, nuclide_index = _build_decay_matrix(chain)
    n_chain = len(chain_nuclide_names)

    # ---- Extract line catalog + half-lives ----------------------------------
    diagnostics = PrecomputeDiagnostics()
    lines, half_lives = _extract_line_catalog(
        chain, chain_nuclide_names, diagnostics,
    )

    # Pre-cache λ per chain nuclide (zero for stable terminals)
    lam_per_index = np.zeros(n_chain, dtype=np.float64)
    for idx, name in enumerate(chain_nuclide_names):
        hl = half_lives[name]
        if hl is not None and hl > 0.0:
            lam_per_index[idx] = log(2.0) / hl

    # Pre-encode ZAI for chain nuclides (for tuple keys)
    chain_zai = {name: _zai_tuple(name) for name in chain_nuclide_names}

    # ---- Main precompute loop ----------------------------------------------
    factors: dict[tuple[int, int, int, int], np.ndarray] = {}
    a_bar: dict[tuple[int, int, int, int], float] = {}
    A_bar: dict[tuple[int, int], float] = {}
    sampling_cdf: dict[tuple[int, int], np.ndarray] = {}
    support_index: dict[tuple[int, int], list[tuple[int, int]]] = {}
    products_by_parent: dict[str, list[str]] = {}

    n_cool = len(cooling_list)

    for alpha_name in parent_list:
        alpha_zai = _zai_tuple(alpha_name)
        # Record which products are visited (chain-side; includes
        # daughters fed via the decay matrix during Ñ propagation).
        products_visited: set[str] = set()

        for E_b_idx, E_q in enumerate(grid_list):
            dkey = (alpha_name, E_q)

            # (1) Embed yield vector — linear-log interp + out-of-grid clamp
            yields_at_E = interp_yields_linear_log(
                yields_by_parent[alpha_name], E_q,
            )
            Y_vec = _embed_yield_vector(
                yields_at_E, nuclide_index, n_chain, dkey, diagnostics,
            )

            # (2) Compute Ñ(t_irr + t_{c,j}) for each j — augmented-matrix CRAM-16.
            #
            # Note: the augmented-matrix integral ∫_0^{t_irr} exp(A·(t_irr−s+t_c)) Y ds
            # equals the augmented Ñ from solving dÑ/dt = Y + A·Ñ with
            # Ñ(0)=0 evaluated at t = t_irr + t_c — i.e. running the
            # *normalized* source-fed ODE for the full duration (irradiation
            # + cooling). This matches the boxed inventory equation exactly because
            # the source vector Y is constant for the duration of irradiation
            # AND zero during cooling, but the augmented matrix exp evaluates
            # ∫_0^t exp(A·(t−s))·Y ds with Y CONSTANT over [0, t]. We achieve
            # the boxed form (source ON for [0, t_irr], OFF for [t_irr,
            # t_irr+t_c]) via the SHIFT formula:
            #   Ñ(t_irr + t_c) = exp(A·t_c) · Ñ(t_irr)
            # i.e. (a) solve the source-ON ODE up to t_irr;
            #     (b) propagate decay-only from t_irr to t_irr + t_c.
            #
            # This decomposition is mathematically identical to the
            # boxed integral and avoids the "source-during-cooling" artifact
            # that a single augmented exp at t = t_irr + t_c would introduce.
            if t_irr > 0.0:
                N_at_t_irr = _cram16_normalized_inventory(A, Y_vec, t_irr)
            else:
                N_at_t_irr = np.zeros(n_chain, dtype=np.float64)

            # For each cooling time: propagate Ñ(t_irr) by exp(A·t_c) (decay
            # only — Y=0 vector for cooling stage). Cram16Solver with the
            # PURE decay matrix and Ñ(t_irr) as the initial condition.
            N_at_t_cool = np.empty((n_cool, n_chain), dtype=np.float64)
            for j, t_c in enumerate(cooling_list):
                if t_c == 0.0:
                    N_at_t_cool[j] = N_at_t_irr
                else:
                    # Pure decay: Ñ(t_irr + t_c) = exp(A·t_c) · Ñ(t_irr)
                    # Cram16Solver(A, n0, dt) = exp(A*dt) @ n0
                    N_at_t_cool[j] = Cram16Solver(A, N_at_t_irr, t_c).real
                    # Preserve tiny positive and signed diagnostic values.
                    if not np.all(np.isfinite(N_at_t_cool[j])):
                        raise ValueError("Nonfinite CRAM16 cooling inventory")

            # (3,4,5) For each chain nuclide K, line ℓ: compute
            # a_{K,ℓ}^α(E_b; t_{c,j}) = λ_K · Ñ_K(t_irr + t_{c,j}) · I_{K,ℓ}.
            # Then ā = max_j a, and support-cutoff at a_min.
            full_a: dict[tuple[int, int], np.ndarray] = {}
            full_a_bar: dict[tuple[int, int], float] = {}

            for K_idx, K_name in enumerate(chain_nuclide_names):
                lam_K = lam_per_index[K_idx]
                if lam_K == 0.0:
                    continue  # Stable: λ_K = 0 → all a_{K,ℓ} = 0
                K_lines = lines.get(K_name, [])
                if not K_lines:
                    continue  # No decay-photon data → all a_{K,ℓ} = 0
                # Per-cooling-time R_K vector
                R_K_per_j = lam_K * N_at_t_cool[:, K_idx]
                # If R_K is identically zero across all j, skip
                if not np.any(R_K_per_j != 0.0):
                    continue
                products_visited.add(K_name)
                for L_idx, (_E_line, I_kl) in enumerate(K_lines):
                    a_per_j = R_K_per_j * I_kl
                    a_bar_val = float(np.max(a_per_j))
                    full_a[(K_idx, L_idx)] = a_per_j
                    full_a_bar[(K_idx, L_idx)] = a_bar_val

            # (6,7,8) Apply support cutoff and assemble sampling CDF.
            n_full = len(full_a)
            supported_keys, policy_record = select_support(full_a_bar,
                policy=support_policy, relative_cutoff=relative_cutoff, a_min=a_min)
            supported_keys.sort()
            n_supported = len(supported_keys)
            diagnostics.support_policy[dkey] = policy_record
            f_omit_val = policy_record["omitted_fraction"]["value"]
            diagnostics.n_lines_full[dkey] = n_full
            diagnostics.n_lines_supported[dkey] = n_supported
            diagnostics.f_omit_source[dkey] = f_omit_val
            # B_omit: response-weighted (requires dose coefficient proxy
            # G̃; the diagnostics module supplies). Placeholder = None.
            diagnostics.b_omit_response[dkey] = None
            diagnostics.yield_clipping_placeholder[dkey] = None

            # Build the sparse output for this (α, E_b). Emit in
            # (K_zai, L_idx) order so that the support_index list is
            # deterministic by ZAI (not by chain-row index) — this is
            # the cross-MPI-rank stable ordering consumed by the photon
            # banking sampling.
            zai_sorted: list[tuple[int, int, int, int]] = []
            for K_idx, L_idx in supported_keys:
                K_name = chain_nuclide_names[K_idx]
                K_zai = chain_zai[K_name]
                zai_sorted.append((K_zai, L_idx, K_idx, L_idx))
            zai_sorted.sort()  # by (K_zai, L_idx) primarily
            support_list: list[tuple[int, int]] = []
            cdf_terms: list[float] = []
            for K_zai, L_idx_out, K_idx, L_idx in zai_sorted:
                key = (alpha_zai, K_zai, L_idx, E_b_idx)
                a_per_j = full_a[(K_idx, L_idx)]
                a_bar_val = full_a_bar[(K_idx, L_idx)]
                # factors = a/ā per-cooling-time
                # a_bar_val > a_min > 0 so division safe
                factors[key] = (a_per_j / a_bar_val).astype(np.float64)
                a_bar[key] = a_bar_val
                support_list.append((K_zai, L_idx))
                cdf_terms.append(a_bar_val)
            A_bar_val = float(sum(cdf_terms)) if cdf_terms else 0.0
            A_bar[(alpha_zai, E_b_idx)] = A_bar_val
            support_index[(alpha_zai, E_b_idx)] = support_list
            if cdf_terms and (not np.isfinite(A_bar_val) or A_bar_val <= 0):
                raise ValueError("Invalid supported absolute emission total")
            sampling_cdf[(alpha_zai, E_b_idx)] = np.asarray(exact_cdf(cdf_terms, ordered_keys=[(alpha_zai, k, line, E_b_idx) for k, line in support_list]), dtype=float)

        products_by_parent[alpha_name] = sorted(products_visited)

    # ---- Assemble provenance ------------------------------------------------
    provenance = PrecomputeProvenance(
        chain_file=(
            str(chain_file) if (chain_file is not None
                                and not isinstance(chain_file, Chain))
            else "<in-memory Chain>"
        ),
        energy_grid_source=grid_source,
        a_min=a_min, support_policy=support_policy, relative_cutoff=relative_cutoff,
        cram_solver="Cram16Solver",
        mpi_rank0=True,
        t_irr_s=float(t_irr),
        n_cooling_times=n_cool,
        n_parents=len(parent_list),
        n_chain_nuclides=n_chain,
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        determinism="deterministic",
    )

    table = PrecomputeTable(
        parents=list(parent_list),
        energy_grid_eV=grid_list,
        cooling_times_s=cooling_list,
        products=products_by_parent,
        lines=lines,
        factors=factors,
        a_bar=a_bar,
        A_bar=A_bar,
        sampling_cdf=sampling_cdf,
        support_index=support_index,
        diagnostics=diagnostics,
        provenance=provenance,
    )

    # ---- MPI broadcast ------------------------------------------------------
    if broadcast:
        table = _maybe_broadcast(table)

    return table


# Unified kernel. Existing CRAM16 entry above is regression-only.
# Retained only for the inherited nonpositive-roundoff branch; never a
# cutoff for positive inventory [atoms*s/event]. No new threshold.
NUMERICAL_ZERO_FLOOR = 16.0 * np.finfo(np.float64).eps
FISSION_MT = 18


class CorrectionFactors(dict):
    """Factors bound to a frozen sampling basis. / 동결 기반 보정인자."""

    def __init__(self, values: Mapping, basis_id: str) -> None:
        super().__init__(values)
        self.basis_id = basis_id
        self.ordered_keys = tuple(values)


def normalized_inventory_segment(
    A: sp.csr_matrix, y: np.ndarray, shape_rate: float, dt_s: float,
    n0: np.ndarray,
) -> np.ndarray:
    """Apply the irradiation solver to one segment, carrying n0 [atoms*s/event].

    A [1/s], y [atoms/event], shape_rate dimensionless, dt_s [s].
    한국어: 이전 구간 종단값을 초기값으로 사용하여 CRAM48로 전파한다.
    Retain every positive CRAM48 component without an inventory cutoff.
    Preserve the inherited zero/tiny-negative branch exactly: values in
    [-NUMERICAL_ZERO_FLOOR, 0] become zero; larger signed diagnostic
    values remain. This is not a physical-positivity guarantee.
    """
    A = sp.csr_matrix(A, dtype=float)
    y, n0 = np.asarray(y, dtype=float), np.asarray(n0, dtype=float)
    n = A.shape[0]
    if (A.shape != (n, n) or y.shape != (n,) or n0.shape != (n,)
            or not np.all(np.isfinite(A.data)) or not np.all(np.isfinite(y))
            or not np.all(np.isfinite(n0)) or not np.isfinite(shape_rate)
            or shape_rate < 0 or not np.isfinite(dt_s) or dt_s < 0):
        raise ValueError("Invalid irradiation segment matrix, seed, state, rate or time")
    if dt_s == 0:
        return n0.copy()
    augmented = sp.bmat([[A, sp.csr_matrix((shape_rate*y).reshape(-1, 1))],
                         [None, sp.csr_matrix((1, 1))]], format="csr")
    final = Cram48Solver(augmented, np.r_[n0, 1.0], dt_s)[:n]
    if not np.all(np.isfinite(final)):
        raise ValueError("Nonfinite irradiation-solver result")
    return np.where((final <= 0.0) & (final >= -NUMERICAL_ZERO_FLOOR),
                    0.0, final)


def _cool48(A: sp.csr_matrix, n0: np.ndarray, times: Sequence[float]) -> np.ndarray:
    """Same-model decay with certified interval arithmetic; legacy name.

    Preserve the full basis and signed state without a cooling floor. Irradiation
    continues to use CRAM48.
    """
    from ._cooling_interval import cooling_action

    matrix = sp.csr_matrix(A, dtype=float, copy=True)
    matrix.sum_duplicates()
    state = np.asarray(n0, dtype=float)
    grid = np.asarray(times, dtype=float)
    if state.ndim != 1 or grid.ndim != 1 or matrix.shape != (len(state), len(state)):
        raise ValueError("Invalid cooling matrix, state or time dimensions")
    out, _ = cooling_action(matrix.indptr, matrix.indices, matrix.data, state, grid)
    return np.asarray(out, dtype=float).reshape((len(grid), len(state)))


def _basis_digest(table: PrecomputeTable) -> str:
    """Bind numerical content, excluding factors/timestamps. / 수치 기반 해시."""
    import hashlib
    import json
    from dataclasses import asdict, is_dataclass

    def canonical(value):
        if sp.issparse(value):
            a = value.tocsr()
            return [list(a.shape), a.indptr.tolist(), a.indices.tolist(), a.data.tolist()]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if is_dataclass(value):
            return canonical(asdict(value))
        if isinstance(value, Mapping):
            return [[canonical(k), canonical(v)] for k, v in sorted(value.items(), key=lambda kv: repr(kv[0]))]
        if isinstance(value, (list, tuple)):
            return [canonical(v) for v in value]
        if isinstance(value, np.generic):
            return value.item()
        return value

    content = [table.schema_version, table.key_arity, table.group_arity,
               table.parents, table.energy_grid_eV, table.lines, table.history,
               table.a_bar, table.A_bar, table.support_index, table.sampling_cdf,
               table._kernel_state]
    return hashlib.sha256(json.dumps(canonical(content), ensure_ascii=True,
                                    allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _response_null_kernel_record(A, names, seed, lines, lambdas, chain_sha256):
    """Bind complete actual stable-seed decay subspace before any cutoff.

    This implementation is deliberately limited to a nonempty nonnegative seed
    entirely in stable zero columns, with no photon lines. Missing unstable
    spectra or a tiny nonzero feed cannot qualify. Absolute inventory is unknown.
    """
    import hashlib
    import json
    matrix = sp.csc_matrix(A, dtype=float, copy=True)
    matrix.sum_duplicates()
    matrix.sort_indices()
    seed = np.asarray(seed, dtype=float)
    lambdas = np.asarray(lambdas, dtype=float)
    if (matrix.shape != (len(names), len(names)) or seed.shape != (len(names),)
            or lambdas.shape != seed.shape or not np.all(np.isfinite(matrix.data))
            or not np.all(np.isfinite(seed)) or np.any(seed < 0)
            or not np.all(np.isfinite(lambdas)) or np.any(lambdas < 0)
            or not np.any(seed > 0) or set(lines) != set(names)):
        raise ValueError("Invalid complete response-null operator/seed/emission basis")
    for row in np.flatnonzero(seed):
        start, end = matrix.indptr[row:row+2]
        if lambdas[row] != 0.0 or lines[names[row]] or np.any(matrix.data[start:end] != 0.0):
            raise ValueError("Response-null seed is not in a complete stable photon-null subspace")
    def digest(value):
        return hashlib.sha256(json.dumps(value, ensure_ascii=True, allow_nan=False,
            separators=(",", ":")).encode()).hexdigest()
    return {"model": "fixed_decay_only_nonfeedback", "zero_root_kernel_initial_condition": True,
        "chain_sha256": chain_sha256,
        "operator_sha256": digest([list(names), matrix.indptr.tolist(), matrix.indices.tolist(), matrix.data.tolist()]),
        "seed_sha256": digest([list(names), seed.tolist()]),
        "emission_sha256": digest([[name, float(lambdas[i]), lines[name]] for i, name in enumerate(names)]),
        "structural_scope": "complete_stable_seed_zero_operator_columns_no_photon_lines"}


def _validate_response_null_table(precompute, *, evidence_context=None):
    """Revalidate typed proof, UNKNOWN state and complete retained photon groups."""
    from .d1s_unified_history import HistoryInput
    history, state = precompute.history, precompute._kernel_state
    if not isinstance(history, HistoryInput) or not state:
        raise ValueError("Response-null table requires validated history/kernel")
    roots = state["roots"]
    history.shapes(roots, evidence_context=evidence_context)
    certificates = history.validated_response_null_certificates(roots, evidence_context=evidence_context)
    if state.get("response_null_evidence") != certificates:
        raise ValueError("Response-null kernel evidence differs from history")
    if set(precompute.A_bar) != {(_zai_tuple(a), mt, eb) for a, mt, eb in roots}:
        raise ValueError("Response-null table must retain every declared root")
    if certificates and history.source_records["response_null_domain"]["cooling_times_s"] != list(precompute.cooling_times_s):
        raise ValueError("Response-null table cooling scope differs")
    if certificates:
        required = ("response_null_lambdas", "response_null_chain_sha256")
        if any(key not in state for key in required):
            raise ValueError("Response-null frozen kernel fields are missing")
        frozen_lambdas = np.asarray(state["response_null_lambdas"], dtype=float)
        chain_digest = state["response_null_chain_sha256"]
        if (frozen_lambdas.shape != (len(state["names"]),)
                or not np.all(np.isfinite(frozen_lambdas))
                or not isinstance(chain_digest, str) or len(chain_digest) != 64
                or any(c not in "0123456789abcdef" for c in chain_digest)):
            raise ValueError("Response-null frozen kernel fields are malformed")
    for root, certificate in certificates.items():
        group = (_zai_tuple(root[0]), root[1], root[2])
        if (group not in state["terminal"] or state["terminal"][group] is not None
                or precompute.A_bar[group] != 0.0 or precompute.support_index.get(group) != []
                or len(precompute.sampling_cdf.get(group, [None]))
                or any((k[0], k[1], k[4]) == group for k in precompute.a_bar)
                or state["source_zero_evidence"]["per_root"].get(group) is not None):
            raise ValueError("Response-null group must retain UNKNOWN inventory and exact empty photon support")
        record = _response_null_kernel_record(state["A"], state["names"], state["seeds"][group],
            precompute.lines, state["response_null_lambdas"], state["response_null_chain_sha256"])
        if dict(certificate["kernel"]) != record:
            raise ValueError("Response-null actual frozen kernel differs from certificate")
    return certificates


def prepare_unified_tallies(
    model: "openmc.Model | None" = None, *, roots: Sequence[tuple[str, int, int]],
    history: object, cooling_times: Sequence[float],
    energy_grid_eV: Sequence[float] | None = None,
    chain_file: "PathLike | Chain | None" = None,
    a_min: float | None = None, broadcast: bool = True,
    support_policy: str = RELATIVE_SUPPORT_POLICY,
    relative_cutoff: float = DEFAULT_RELATIVE_CUTOFF,
) -> PrecomputeTable:
    """Construct five-axis activation/fission tables with the CRAM48 irradiation solver.

    Versioned relative support is used; explicit historical a_min requires
    support_policy="absolute_legacy_v1". CDF uses exact binary64-weight prefixes.

    Each root consumes a distinct dimensionless history; a table applies
    only within history.scope_id, before spatial summation.
    한국어: 독립 핵분열 수율과 활성화 분기를 같은 전체 사슬 기저에 삽입한다.
    Missing source data never selects a constant or reference fallback.
    """
    import copy
    import hashlib
    from pathlib import Path
    from .d1s_unified_history import HistoryInput, HistoryNotReadyError

    if not isinstance(history, HistoryInput):
        raise HistoryNotReadyError("NOT_READY: an explicit HistoryInput is required")
    roots = tuple(roots)
    if not roots or len(set(roots)) != len(roots):
        raise ValueError("roots must be nonempty and unique")
    for root in roots:
        if (len(root) != 3 or not isinstance(root[0], str)
                or not isinstance(root[1], int) or isinstance(root[1], bool)
                or not isinstance(root[2], int) or isinstance(root[2], bool)
                or root[1] <= 0 or root[2] < 0
                or (root[1] != FISSION_MT and root[2] != 0)):
            raise ValueError(f"Invalid five-axis root {root}")
    shapes = history.shapes(roots)
    certificates = history.validated_zero_certificates(roots)
    response_null = history.validated_response_null_certificates(roots)
    times = np.asarray(cooling_times, dtype=float)
    if times.ndim != 1 or len(times) == 0 or not np.all(np.isfinite(times)) or np.any(times < 0):
        raise ValueError("Finite nonnegative cooling times are required")
    select_support({}, policy=support_policy, relative_cutoff=relative_cutoff, a_min=a_min)
    chain = _get_chain(chain_file)
    response_chain_hash = None
    if response_null:
        chain_path = chain_file if isinstance(chain_file, (str, Path)) else getattr(chain, "_xml_path", None)
        if chain_path is None and chain_file is None:
            chain_path = openmc.config.get("chain_file")
        if chain_path is None:
            raise ValueError("Response-null requires actual pinned chain file")
        with Path(chain_path).open("rb") as stream:
            response_chain_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        domain = history.source_records["response_null_domain"]
        if domain["cooling_times_s"] != times.tolist() or not any(
                pin["sha256"] == response_chain_hash for pin in domain["bindings"]["chain"]):
            raise ValueError("Response-null chain/cooling scope mismatch")
    A, names, index = _build_decay_matrix(chain)  # self-target fold unchanged
    if len(index) != len(names):
        raise ValueError("Chain basis contains duplicate nuclides")
    by_name = {n.name: n for n in chain.nuclides}
    if any(root[0] not in index for root in roots):
        raise HistoryNotReadyError("NOT_READY: root missing from chain basis")
    fission_parents = sorted({r[0] for r in roots if r[1] == FISSION_MT})
    fy = load_fission_yields(chain, fission_parents) if fission_parents else {}
    if energy_grid_eV is None:
        grid = sorted({float(e) for data in fy.values() for e in data})
    else:
        grid = [float(e) for e in energy_grid_eV]
    if (any(not np.isfinite(e) or e <= 0 for e in grid)
            or any(b <= a for a, b in zip(grid, grid[1:]))):
        raise ValueError("Energy grid must be finite, positive and strictly ordered")
    if fission_parents and (not grid or any(r[2] >= len(grid) for r in roots if r[1] == FISSION_MT)):
        raise HistoryNotReadyError("NOT_READY: missing fission incident grid support")
    diagnostics = PrecomputeDiagnostics()
    lines, half_lives = _extract_line_catalog(chain, names, diagnostics, use_chain_sources=True)
    lambdas = np.array([0.0 if half_lives[n] is None else log(2)/half_lives[n] for n in names])
    table = PrecomputeTable(parents=sorted({r[0] for r in roots}, key=_zai_tuple),
                            energy_grid_eV=grid, cooling_times_s=times.tolist(), lines=lines,
                            diagnostics=diagnostics, schema_version=1, key_arity=5,
                            group_arity=3, history=copy.deepcopy(history))
    terminal, line_rows, seeds = {}, {}, {}
    for root in roots:
        alpha, mt, eb = root
        if mt == FISSION_MT:
            seed_map = interp_yields_linear_log(fy[alpha], grid[eb])  # independent atoms/event
        else:
            # Sum physical daughter branches once; unit-vector roots
            # are the single-daughter special case, with no walker path choice.
            matches = [rx for rx in by_name[alpha].reactions
                       if openmc.data.REACTION_MT.get(rx.type) == mt]
            if not matches:
                raise HistoryNotReadyError(f"NOT_READY: no activation branching for {root}")
            seed_map = {}
            for rx in matches:
                if not np.isfinite(rx.branching_ratio) or rx.branching_ratio < 0:
                    raise ValueError(f"Invalid activation branching for {root}")
                if rx.target is not None:
                    seed_map[rx.target] = seed_map.get(rx.target, 0.0) + rx.branching_ratio
        if root in response_null and (not seed_map or any(name not in index for name in seed_map)):
            raise ValueError("Response-null seed is incomplete in chain basis")
        seed = _embed_yield_vector(seed_map, index, len(names), root, diagnostics)
        if not np.all(np.isfinite(seed)):
            raise ValueError("Nonfinite event seed")
        group = (_zai_tuple(alpha), mt, eb)
        if root in response_null:
            record = _response_null_kernel_record(A, names, seed, lines, lambdas, response_chain_hash)
            if dict(response_null[root]["kernel"]) != record:
                raise ValueError(f"Response-null actual kernel binding mismatch for {root}")
            # This is a photon projection; no absolute terminal or history shape is invented.
            terminal[group], seeds[group] = None, seed
            table.A_bar[group] = 0.0
            table.support_index[group] = []
            table.sampling_cdf[group] = np.asarray([], dtype=float)
            diagnostics.n_lines_full[root] = diagnostics.n_lines_supported[root] = 0
            diagnostics.f_omit_source[root] = None
            diagnostics.b_omit_response[root] = None
            diagnostics.support_policy[root] = {"policy": support_policy,
                "status": "CERTIFIED_COMPLETE_RESPONSE_NULL", "certificate_kind": response_null[root]["kind"]}
            continue
        n0 = np.zeros(len(names))
        for shape, dt in zip(shapes[root], np.diff(history.edges_s)):
            n0 = normalized_inventory_segment(A, seed, float(shape), float(dt), n0)
        terminal[group], seeds[group] = n0, seed
        cooled = _cool48(A, n0, times)
        if root in certificates and (np.any(n0 != 0.0) or np.any(cooled != 0.0)):
            raise ValueError(f"Certified-zero kernel state is nonzero for {root}")
        full = {}
        visited = set(table.products.get(alpha, []))
        for row, name in enumerate(names):
            emission = lambdas[row] * cooled[:, row]  # true lambda, not folded removal
            if not np.any(emission):
                continue
            for line, (_, intensity) in enumerate(lines[name]):
                key = (group[0], mt, _zai_tuple(name), line, eb)
                values = emission * intensity
                full[key] = (float(np.max(values)), values)
                line_rows[key] = (row, float(lambdas[row] * intensity))
                visited.add(name)
        table.products[alpha] = [n for n in names if n in visited]
        supported, policy_record = select_support({k: a for k, (a, _) in full.items()},
            policy=support_policy, relative_cutoff=relative_cutoff, a_min=a_min)
        supported.sort()
        total = sum(full[k][0] for k in supported)
        diagnostics.support_policy[root] = policy_record
        diagnostics.n_lines_full[root] = len(full)
        diagnostics.n_lines_supported[root] = len(supported)
        diagnostics.f_omit_source[root] = policy_record["omitted_fraction"]["value"]
        diagnostics.b_omit_response[root] = None
        diagnostics.yield_clipping_placeholder[root] = None
        table.A_bar[group] = total
        table.support_index[group] = [(k[2], k[3]) for k in supported]
        if supported and (not np.isfinite(total) or total <= 0):
            raise ValueError("Invalid supported emission total")
        cdf = np.asarray(exact_cdf([full[k][0] for k in supported], ordered_keys=supported), dtype=float)
        if supported and (not np.all(np.isfinite(cdf)) or np.any(cdf > 1.0)
                          or np.any(np.diff(np.r_[0.0, cdf]) <= 0.0)):
            raise ValueError("Supported CDF is not finite and strictly increasing")
        table.sampling_cdf[group] = cdf
        for key in supported:
            envelope, values = full[key]
            table.a_bar[key] = envelope
            table.factors[key] = values / envelope
    table.provenance = PrecomputeProvenance(
        chain_file=str(chain_file), energy_grid_source="explicit or chain NFY union",
        a_min=a_min, support_policy=support_policy, relative_cutoff=relative_cutoff, cram_solver="irradiation:Cram48Solver/SOLV-3;cooling:outward-Decimal-Taylor-squaring+rational-stable2/E10-v2", t_irr_s=float(history.edges_s[-1]),
        n_cooling_times=len(times), n_parents=len(table.parents), n_chain_nuclides=len(names))
    source_paths = [Path(__file__), Path(__file__).with_name("d1s_unified_history.py"),
                    Path(__file__).with_name("d1s_method_f_yields.py"),
                    Path(__file__).with_name("cram.py"),
                    Path(__file__).with_name("_cooling_interval.py"),
                    Path(__file__).with_name("_d1s_numeric.py")]
    chain_path = chain_file if isinstance(chain_file, (str, Path)) else getattr(chain, "_xml_path", None)
    if chain_path is None and chain_file is None:
        chain_path = openmc.config.get("chain_file")
    if chain_path is not None:
        source_paths.append(Path(chain_path))
    # Source-generated inventory is structurally zero only with
    # zero irradiation or zero absolute root histories here. Empty support
    # alone is not evidence: a cutoff or absent photon data can also cause it.
    # Derive from validated absolute rates, not underflowed shapes/user flags.
    zero_irradiation = float(history.edges_s[-1]) == 0.0 and not response_null
    zero_roots = {(_zai_tuple(alpha), mt, eb):
                  ((alpha, mt, eb) not in response_null and
                   not bool(np.any(np.asarray(history.rates_per_s[(alpha, mt, eb)]) != 0)))
                  for alpha, mt, eb in roots}
    source_zero_evidence = {
        "criterion": "E42/E53/E60", "zero_irradiation": zero_irradiation,
        "zero_initial_kernel_state": True,
        "all_root_rates_zero": all(zero_roots.values()),
        "all_roots_zero": zero_irradiation or all(zero_roots.values()),
        "per_root": {group: ("zero_irradiation" if zero_irradiation
                              else "zero_root_history" if zero else None)
                     for group, zero in zero_roots.items()},
    }
    if certificates:
        source_zero_evidence["certified_zero_roots"] = copy.deepcopy(certificates)
        for alpha, mt, eb in certificates:
            group = (_zai_tuple(alpha), mt, eb)
            if (table.A_bar[group] != 0.0 or table.support_index[group]
                    or len(table.sampling_cdf[group])):
                raise ValueError(f"Certified-zero group has nonzero support: {group}")
            source_zero_evidence["per_root"][group] = "certified_zero_production"
    table._kernel_state = {"A": A, "names": names, "roots": roots, "seeds": seeds,
                           "terminal": terminal, "line_rows": line_rows,
                           "a_min": a_min, "support_policy": support_policy,
                            "relative_cutoff": relative_cutoff, "support_records": diagnostics.support_policy,
                            "cdf_algorithm": CDF_ALGORITHM, "solver": "irradiation:Cram48Solver/SOLV-3;cooling:outward-Decimal-Taylor-squaring+rational-stable2/E10-v2",
                           "irradiation_solver": "Cram48Solver/SOLV-3",
                           "cooling_solver": "outward-Decimal-Taylor-squaring+rational-stable2/E10-v2",
                           "cooling_floor": None,
                           "cooling_negative_policy": "signed_no_clipping",
                           "floor": NUMERICAL_ZERO_FLOOR,
                           "floor_scope": "irradiation_nonpositive_roundoff_only",
                           "positive_inventory_floor": None,
                           "negative_roundoff_policy": "irradiation_inherited_closed_interval_minus_floor_to_zero;cooling_signed_no_clipping",
                           "source_zero_evidence": source_zero_evidence,
                           "response_null_evidence": copy.deepcopy(response_null),
                           "response_null_lambdas": np.array(lambdas, dtype=float, copy=True),
                           "response_null_chain_sha256": response_chain_hash,
                           "source_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}}
    table.basis_id = _basis_digest(table)
    table.factors = CorrectionFactors(table.factors, table.basis_id)
    return _maybe_broadcast(table) if broadcast else table


def evaluate_correction_factors(
    precompute: PrecomputeTable, cooling_times: Sequence[float],
) -> CorrectionFactors:
    """Re-evaluate on stored support and denominator; never refreeze.

    한국어: 저장된 포락과 지지집합을 유지하므로 1 초과 인자를 허용한다.
    """
    if precompute.schema_version != 1 or not precompute._kernel_state:
        raise ValueError("A unified frozen kernel is required")
    if not precompute.basis_id or _basis_digest(precompute) != precompute.basis_id:
        raise ValueError("Stale or modified frozen basis")
    if (getattr(precompute.history, "certified_zero_roots", {})
            or getattr(precompute.history, "response_null_roots", {})):
        precompute.history.shapes(precompute._kernel_state["roots"])
    response_null = getattr(precompute.history, "response_null_roots", {})
    if response_null:
        _validate_response_null_table(precompute)
        if list(cooling_times) != precompute.cooling_times_s:
            raise ValueError("Response-null factors require the certified cooling scope")
    times = np.asarray(cooling_times, dtype=float)
    if times.ndim != 1 or not len(times) or not np.all(np.isfinite(times)) or np.any(times < 0):
        raise ValueError("Invalid cooling times")
    state, out = precompute._kernel_state, {}
    for group, n0 in state["terminal"].items():
        if n0 is None:
            if precompute.support_index[group]:
                raise ValueError("Unknown response-null inventory cannot have photon support")
            continue
        cooled = _cool48(state["A"], n0, times)
        for emitter, line in precompute.support_index[group]:
            key = (group[0], group[1], emitter, line, group[2])
            row, coefficient = state["line_rows"][key]
            out[key] = coefficient * cooled[:, row] / precompute.a_bar[key]
    return CorrectionFactors(out, precompute.basis_id)
