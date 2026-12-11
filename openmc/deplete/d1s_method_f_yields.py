"""D1S-F Method F fission-yield data access.

Developer: Sunghwan Yun
Institution: KAERI

This module exposes the chain-XML-already-loaded fission yield distributions
(``openmc.deplete.Nuclide.yield_data``: :class:`FissionYieldDistribution`) via
a clean dict-of-dict API suitable for downstream normalized-inventory
precompute consumption. It also provides linear-log interpolation between
tabulated incident-energy grid points.

Architectural decisions
-----------------------
1. **No ENDF NFY re-parsing.** The OpenMC depletion chain XML already
   embeds the ENDF/B-VIII.0 NFY independent-yield tables (see
   :class:`openmc.deplete.chain.Chain.from_endf` and
   :meth:`openmc.deplete.nuclide.FissionYieldDistribution.from_xml_element`).
   This module reads from the already-parsed in-memory :class:`Chain` rather than
   re-loading the raw NFY sub-library; this preserves provenance (chain
   XML SHA recorded in the audit log) and avoids duplicate data paths.
2. **Independent yields only.** This module returns independent yields
   ``Y^{ind}_{alpha,m}(E_q)`` (units: nuclei/fission;
   non-probabilistic; sum ~ 2 per fission). Cumulative yields and
   normalized inventory ``\\tilde{N}(t)`` are precompute responsibilities.
3. **Parent dependence preserved.** API is keyed by parent nuclide
   name (GNDS string, e.g. ``"U235"``); each parent's yield table is
   returned independently with no mixing across parents.
4. **Product identity preserved (incl. metastable).** Product keys
   inside each yield table are unmodified GNDS strings from the chain
   (e.g. ``"Cs137"`` and ``"Cs137_m1"`` are distinct keys). The
   ground/metastable separation is honored at the index level.
5. **No silent normalization.** Yields are returned verbatim from the
   chain. Any clipping / renormalization is the responsibility of
   downstream precompute (yield clipping audit) and the diagnostics module
   (δ_Y / δ_a metrics); this module carries no such logic.
6. **Missing-data behavior is explicit, not silent.** If a caller
   requests yields for a parent that has no ``yield_data`` in the
   chain, this module raises :class:`MissingFissionYieldError` with the parent
   name. The chain's own ``replace_missing_fpy`` fallback (used by
   coupled-operator depletion) is NOT applied here — Method F requires
   the user to be aware of which parents are FY-backed and which are
   not.

한국어
------
핵분열 수율 모듈: OpenMC depletion chain XML 에 이미 적재되어 있는 핵분열 수율
분포(:class:`FissionYieldDistribution`)를 깨끗한 dict-of-dict API 로 노출.
- ENDF/B-VIII.0 NFY 라이브러리를 다시 파싱하지 않음 (chain XML 이 이미
  파싱된 결과를 보유; 단일 source-of-truth).
- Independent yield 만 다룸 (cumulative 는 사전계산의 Bateman 후 단계).
- Parent(α) 의존성 보존 — parent 별로 독립적인 yield 테이블 반환.
- Product 식별성 보존 (Cs137 vs Cs137_m1 같은 metastable 구분 유지).
- 어떠한 silent normalization / clipping 도 수행하지 않음
  (사전계산/진단 모듈의 audit 책임).
- yield_data 가 없는 parent 에 대한 조회는 명시적 예외
  (:class:`MissingFissionYieldError`) — chain 의 replace_missing_fpy
  fallback 은 본 모듈에서 적용하지 않음.
"""
# pragma: F-side module (fission yields)

from __future__ import annotations

from math import log
from typing import TYPE_CHECKING, Mapping

import numpy as np

import openmc

from .chain import Chain, _get_chain

if TYPE_CHECKING:
    from ..checkvalue import PathLike


__all__ = [
    "MissingFissionYieldError",
    "load_fission_yields",
    "interp_yields_linear_log",
    "get_fissionable_nuclides",
]


# -----------------------------------------------------------------------------
# Custom exception
# -----------------------------------------------------------------------------


class MissingFissionYieldError(LookupError):
    """Raised when a requested parent has no fission-yield data in the chain.

    Method F requires the caller to be aware of which
    fissionable parents are backed by ENDF/B FY tables in the loaded
    depletion chain. Unlike the depletion-operator default
    ``replace_missing_fpy`` substitution (chain.py L185-230), this module does not
    silently substitute another parent's yields — that decision belongs
    to the downstream auditable logic (precompute / audit), not to
    the data-access layer.

    한국어
    ------
    본 모듈은 누락된 FPY 를 자의적으로 대체하지 않고 명시적 예외로 보고.
    """

    def __init__(self, parent: str, message: str | None = None) -> None:
        self.parent = parent
        msg = message or (
            f"No fission-yield data for parent nuclide '{parent}' in the "
            "loaded depletion chain. Method F requires explicit "
            "FY-backed parents; the chain's replace_missing_fpy fallback "
            "is intentionally NOT applied at the data-access layer."
        )
        super().__init__(msg)


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------


def load_fission_yields(
    chain_file: "PathLike | Chain | None" = None,
    parents: "list[str] | None" = None,
) -> dict:
    """Load independent fission yields keyed by parent and incident energy.

    Returns the chain-XML-already-parsed independent yields
    :math:`Y^{ind}_{\\alpha, m}(E_q)` in a plain nested-dict structure
    suitable for downstream normalized-inventory precompute. No data
    transformation is applied — values are passed through verbatim from
    :class:`FissionYieldDistribution`.

    Parameters
    ----------
    chain_file : path-like or :class:`openmc.deplete.Chain` or None, optional
        Depletion chain XML path, an in-memory :class:`Chain`, or
        ``None`` to read from ``openmc.config['chain_file']``. Delegates
        to :func:`openmc.deplete.chain._get_chain`; raises the same
        :class:`openmc.exceptions.DataError` if no chain is configured.
    parents : list of str or None, optional
        If supplied, restrict output to these parent nuclide names
        (GNDS strings, e.g. ``["U235", "Pu239"]``). Missing parents
        raise :class:`MissingFissionYieldError`. If ``None``, every
        ``Nuclide`` in the chain that has ``yield_data`` is included.

    Returns
    -------
    dict[str, dict[float, dict[str, float]]]
        Nested mapping ``yields[parent][E_q_eV][product]`` -> independent
        yield ``Y^{ind}(product | parent, E_q)`` in [nuclei/fission].
        Outer key: parent GNDS name (e.g. ``"U235"``). Middle key:
        incident neutron energy in [eV] (e.g. ``0.0253`` thermal,
        ``500000.0`` fast, ``1.4e7`` 14 MeV — exact grid follows the
        chain XML, typically the ENDF/B-VIII.0 3-energy grid). Inner
        key: product nuclide GNDS name with metastable suffix preserved
        (e.g. ``"Cs137"`` ≠ ``"Cs137_m1"``).

    Raises
    ------
    MissingFissionYieldError
        If ``parents`` includes a name that does not exist in the chain
        or whose chain ``Nuclide.yield_data`` is ``None``.
    openmc.exceptions.DataError
        Propagated from :func:`_get_chain` if no chain is configured.

    한국어
    ------
    chain XML 이 이미 적재한 independent yield 를 dict-of-dict 형태로
    반환. ``yields[parent][E_q_eV][product]`` 구조; 단위는
    nuclei/fission. parent 와 product 이름은 GNDS (metastable 접미
    ``_m1`` 포함) 그대로 보존. silent 변환 없음.
    """
    chain = _get_chain(chain_file)

    # Build name -> Nuclide lookup once
    chain_by_name = {nuc.name: nuc for nuc in chain.nuclides}

    if parents is None:
        # Include every chain nuclide that has yield_data
        target_names = [
            name for name, nuc in chain_by_name.items()
            if nuc.yield_data is not None
        ]
    else:
        target_names = list(parents)

    out: dict[str, dict[float, dict[str, float]]] = {}
    for parent_name in target_names:
        nuc = chain_by_name.get(parent_name)
        if nuc is None:
            raise MissingFissionYieldError(
                parent_name,
                f"Parent nuclide '{parent_name}' is not present in the "
                "loaded depletion chain.",
            )
        if nuc.yield_data is None:
            raise MissingFissionYieldError(parent_name)

        # FissionYieldDistribution is a Mapping[float, FissionYield];
        # FissionYield is a Mapping[str, float]. We unpack to plain
        # dict-of-dict so downstream code does not need to import the
        # FissionYieldDistribution class.
        fydist = nuc.yield_data
        per_parent: dict[float, dict[str, float]] = {}
        for energy in fydist.energies:
            fy = fydist[energy]
            # FissionYield products / yields arrays are tuple/ndarray;
            # build a plain dict preserving exact product spellings.
            per_parent[float(energy)] = {
                str(prod): float(val) for prod, val in fy.items()
            }
        out[parent_name] = per_parent

    return out


def interp_yields_linear_log(
    yields_per_parent: Mapping[float, Mapping[str, float]],
    energy_eV: float,
) -> dict[str, float]:
    """Linear-log interpolation of fission yields at incident energy.

    Interpolation between tabulated
    grid energies :math:`E_q` is linear in :math:`\\log E`:

    .. math::

        Y(E) = Y(E_{q,-})
             + [Y(E_{q,+}) - Y(E_{q,-})]
               \\cdot \\frac{\\log E - \\log E_{q,-}}
                         {\\log E_{q,+} - \\log E_{q,-}}

    where :math:`E_{q,-}, E_{q,+}` are the two consecutive grid points
    bracketing :math:`E`. Out-of-grid energies clamp to the nearest
    endpoint (no extrapolation).

    Non-negativity preservation: log-space linear interpolation cannot
    produce negative yields if both endpoints are non-negative.
    This module does not pre-screen for negative endpoints — that
    is the yield-clipping audit's responsibility.

    Parameters
    ----------
    yields_per_parent : Mapping[float, Mapping[str, float]]
        Per-energy yield maps for a single parent, as returned by
        ``load_fission_yields(...)[parent]``. Keys: incident neutron
        energy in [eV]; values: ``{product: Y_independent}`` dicts.
    energy_eV : float
        Incident neutron energy at which to interpolate, in [eV].
        Must be strictly positive (``log(0)`` undefined). Out-of-grid
        values clamp to the nearest tabulated endpoint.

    Returns
    -------
    dict[str, float]
        Interpolated independent yields ``{product: Y(product | E)}``
        in [nuclei/fission]. The product set is the union of products
        present at the two bracketing grid points; products present at
        only one endpoint use the rule
        ``Y(missing endpoint) = 0`` consistent with
        :class:`FissionYieldDistribution`'s sparse-encoding convention.

    Raises
    ------
    ValueError
        If ``yields_per_parent`` is empty or ``energy_eV <= 0``.

    한국어
    ------
    linear-log 보간 규칙 구현. 격자 외부 에너지는
    가장 가까운 끝점으로 clamp (외삽 금지). 두 끝점 중 한 곳에만 존재하는
    product 는 부재한 끝점에서 yield=0 으로 가정.
    """
    if not yields_per_parent:
        raise ValueError(
            "yields_per_parent is empty — no tabulated energies available "
            "for interpolation."
        )
    if energy_eV <= 0.0:
        raise ValueError(
            f"energy_eV must be strictly positive for log-space "
            f"interpolation; got {energy_eV}."
        )

    energies = sorted(yields_per_parent.keys())

    # Out-of-grid clamps
    if energy_eV <= energies[0]:
        return {
            str(p): float(v) for p, v in yields_per_parent[energies[0]].items()
        }
    if energy_eV >= energies[-1]:
        return {
            str(p): float(v) for p, v in yields_per_parent[energies[-1]].items()
        }

    # Find bracketing pair (E_lo, E_hi) s.t. E_lo < energy_eV < E_hi
    # Linear scan is sufficient — ENDF NFY grids are tiny (3 points typical).
    E_lo = energies[0]
    E_hi = energies[-1]
    for idx in range(len(energies) - 1):
        if energies[idx] <= energy_eV <= energies[idx + 1]:
            E_lo = energies[idx]
            E_hi = energies[idx + 1]
            break

    log_e = log(energy_eV)
    log_lo = log(E_lo)
    log_hi = log(E_hi)
    # log_hi > log_lo guaranteed (energies strictly ascending after sort
    # AND distinct because chain XML stores distinct E_q grid points)
    frac = (log_e - log_lo) / (log_hi - log_lo)

    yields_lo = yields_per_parent[E_lo]
    yields_hi = yields_per_parent[E_hi]

    # Union of product sets; missing endpoint -> 0 (sparse-yield convention)
    all_products = set(yields_lo.keys()) | set(yields_hi.keys())

    interpolated: dict[str, float] = {}
    for product in all_products:
        y_lo = float(yields_lo.get(product, 0.0))
        y_hi = float(yields_hi.get(product, 0.0))
        interpolated[str(product)] = y_lo + frac * (y_hi - y_lo)

    return interpolated


def get_fissionable_nuclides(
    model_or_materials,
    chain_file: "PathLike | Chain | None" = None,
) -> list[str]:
    """Return the set of fissionable parent nuclides present in a model.

    A parent nuclide is considered "fissionable" for Method F if it:

    1. Appears in at least one material in the model, AND
    2. Has a ``"fission"`` reaction recorded in the depletion chain, AND
    3. Has ``yield_data`` (a :class:`FissionYieldDistribution`) attached
       in the chain — i.e. it is FY-backed in the loaded chain XML.

    The returned list is sorted by (Z, A, metastable) for deterministic
    ordering across MPI ranks (per :mod:`openmc.data.zam`). This
    deterministic ordering is required downstream by the precompute's MPI
    broadcast and by FissionParentFilter bin-index stability.

    Parameters
    ----------
    model_or_materials : :class:`openmc.Model` or :class:`openmc.Materials` or iterable of :class:`openmc.Material`
        Source of the nuclide set. If an :class:`openmc.Model`, materials
        are taken from ``model._materials_by_id.values()`` (mirroring the
        Method D :func:`openmc.deplete.d1s.get_radionuclides`
        convention). If an iterable of :class:`openmc.Material`, each
        material is scanned via ``Material.get_nuclides()``.
    chain_file : path-like or :class:`openmc.deplete.Chain` or None, optional
        Same semantics as in :func:`load_fission_yields`.

    Returns
    -------
    list of str
        Sorted GNDS names of fissionable parents (e.g.
        ``["U235", "U238", "Pu239"]``). Sort key: ``(Z, A, metastable)``.

    Raises
    ------
    openmc.exceptions.DataError
        If no chain is configured (propagated from :func:`_get_chain`).

    Notes
    -----
    The set is limited to nuclides with non-zero macroscopic fission xs
    at any tabulated E_q; this function uses the chain reaction-graph as
    the structural proxy (the chain encodes fission reactions from
    cross-section data ingestion).

    한국어
    ------
    모델 (또는 materials) 에 존재하면서 (a) chain 에 ``"fission"`` 반응이
    등록되어 있고 (b) ``yield_data`` 가 부착된 핵종을 반환. (Z, A,
    metastable) 기준 정렬로 MPI rank 간 결정성 보장.
    """
    chain = _get_chain(chain_file)
    chain_by_name = {nuc.name: nuc for nuc in chain.nuclides}

    # Collect nuclide names present in the model/materials
    model_nuclides: set[str] = set()
    if hasattr(model_or_materials, "_materials_by_id"):
        # openmc.Model
        for mat in model_or_materials._materials_by_id.values():
            model_nuclides.update(mat.get_nuclides())
    else:
        # Iterable of materials (e.g. openmc.Materials or list)
        for mat in model_or_materials:
            model_nuclides.update(mat.get_nuclides())

    fissionable: list[str] = []
    for name in model_nuclides:
        nuc = chain_by_name.get(name)
        if nuc is None:
            continue
        if nuc.yield_data is None:
            continue
        # Check reactions for fission entry
        has_fission = any(
            getattr(rx, "type", None) == "fission" for rx in nuc.reactions
        )
        if not has_fission:
            continue
        fissionable.append(name)

    # Deterministic order by (Z, A, metastable) for cross-rank stability
    def _sort_key(nname: str) -> tuple[int, int, int]:
        z, a, m = openmc.data.zam(nname)
        return (z, a, m)

    fissionable.sort(key=_sort_key)
    return fissionable
