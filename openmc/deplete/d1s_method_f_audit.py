# Developer: Sunghwan Yun
# Institution: KAERI
"""D1S-F Method F diagnostics and audit.

The versioned audit supersedes the historical percentage interpretation below: B_omit stays
dimensional, while flagged_resp compares the exact omitted/full response ratio.
Missing, zero, signed, and unrepresentable measures have explicit scoped states;
None is unevaluated, never a passing response-percentage decision.


This module produces the provenance audit log for Method F runs:
yield-clipping metrics (delta_Y, delta_a),
support-omission metrics (f_omit, B_omit),
branch-correction Case detection, and the per-run JSON audit log.

Every function of this module is implemented except one entry point,
:func:`compute_library_sensitivity_decomposition`, which raises
NotImplementedError: it is not implemented in this version.

AUDIT DISCIPLINE — DIAGNOSTICS MEASURE, THEY DO NOT CORRECT
-----------------------------------------------------------
Every function in this module is a *measurement* / *audit* surface:

* :func:`compute_yield_clipping_metrics` computes ``delta_Y`` / ``delta_a``
  by COMPARING a full (pre-clip) yield/coefficient vector against a
  clipped (post-clip) one. It NEVER itself clips or renormalizes; it
  reports how large a clip already applied upstream was. The inputs are
  consumed read-only.
* :func:`compute_support_omission_metrics` computes ``f_omit`` /
  ``B_omit`` by SUMMING the source strength (and response-weighted
  bound) of the (K, L) bins that fell below ``a_min``. It NEVER omits a
  bin itself (the precompute already decided the support set) and NEVER renormalizes
  the precompute table. It only measures what was already excluded.
* :func:`write_method_f_audit_log` SERIALIZES the precompute table's
  diagnostics + provenance to JSON. It reads the precompute table; it
  does not mutate any of its arrays/dicts.

If any code here were to change a precompute-table value, that would be
renormalization creep and a scope violation. None of it does. This is
the audit-only boundary.

BRANCH-CORRECTION AUDIT SCAFFOLD: ``detect_branch_correction_case`` returns
a label from the settings only: ``'analog'`` for a run without survival
biasing or weight windows and a *diagnostic* ``'A.ii'`` label when either is
on. The label applies no factor. The banking (src/method_f_banking.cpp)
applies the branch correction ``C = sigma_f/sigma_t`` at every collision
with a fissionable nuclide, with or without variance reduction;
``ANALOG_BRANCH_CORRECTION_FACTOR`` (1.0) is a reported constant that the
banking does not read.

한국어
------
D1S-F 방식 F 의 진단 및 감사 로그 모듈. 수율 절단 척도
(delta_Y, delta_a), support omission 척도 (f_omit, B_omit),
분기 보정 Case 검출 그리고 실행별 JSON 감사 로그 작성.
compute_library_sensitivity_decomposition 하나를 제외한 모든 함수가 구현되어
있다. 진단 모듈의 모든 함수는 *측정/감사* 용도이며 사전계산
테이블의 값을 변경하지 않는다 (진단은 측정할 뿐 보정하지 않는다).
"""
# pragma: F-side module (diagnostics)

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Mapping, Sequence

if TYPE_CHECKING:
    from .d1s_method_f_precompute import PrecomputeTable


__all__ = [
    "write_method_f_audit_log",
    "audit_unified_reduction",
    "compute_yield_clipping_metrics",
    "compute_support_omission_metrics",
    "compute_library_sensitivity_decomposition",
    "detect_branch_correction_case",
    "BRANCH_CORRECTION_CASES",
    "ANALOG_BRANCH_CORRECTION_FACTOR",
    "DEFAULT_EPS_YIELD",
    "DEFAULT_EPS_SUPP_SRC",
    "DEFAULT_EPS_SUPP_RESP",
]


# -----------------------------------------------------------------------------
# Module-level audit thresholds (specification defaults; this module owns these)
# -----------------------------------------------------------------------------

#: Yield-clipping tolerance epsilon_yield (default 0.5%)
#: ("delta_a(E) > epsilon_yield (default 0.5%)"). When the measured
#: delta_a exceeds this, the audit FLAGS a recommendation (nearest-point
#: interpolation or library-level data correction). This module does NOT itself
#: apply the correction — the flag is diagnostic. 한국어: 수율 절단 허용오차.
DEFAULT_EPS_YIELD: float = 5.0e-3

#: Source-strength support-omission tolerance epsilon_supp,src (default 1%)
#: ("default epsilon_supp,src = 1%"). 한국어: source
#: 기반 support omission 허용오차.
DEFAULT_EPS_SUPP_SRC: float = 1.0e-2

#: Response-weighted support-omission threshold epsilon_supp,resp = 1E-3
#: (the specification default).
#:
#: Quantity compared with it: the omitted share of the envelope-weighted
#: line response,
#:     sum_{k omitted} a_bar_k * G_k  /  sum_{k all, a_bar_k > 0} a_bar_k * G_k,
#: where G_k is the caller's response proxy and a_bar_k is the line
#: envelope, the maximum of a_k(t) over the precompute cooling grid. The
#: support set itself is chosen relative to the envelope sum over the
#: cooling grid: a line is kept when a_bar_k exceeds the relative cutoff
#: (default 1E-15) times sum_k a_bar_k. The threshold is therefore a share
#: of an envelope sum; it is not "0.1 % of expected dose".
#:
#: Reach: neither the support cut nor this threshold bounds the omitted
#: share at an individual cooling time t, s(t) = sum_omitted a_k(t) G_k /
#: sum_all a_k(t) G_k. s(t) exceeds the envelope share when the kept
#: lines have decayed far below their envelopes at t while an omitted
#: line has grown in. Observed in a production calculation, root Zr96
#: MT107, emitter Nb93m: the omitted lines hold 5.4851E-16 of the root's
#: envelope sum, and from 30 d cooling on they carry an omitted source
#: share of 1.25E-5 (1.2489E-5), about 2.3E10 times their envelope
#: fraction. Y93 sets the envelope at 1 d; Nb93m grows in from Zr93.
#:
#: 한국어: response 가중 support omission 문턱 (1E-3). 비교 대상은 냉각
#: 격자에 걸친 포락 a_bar_k (냉각 격자 위 a_k(t) 의 최대) 로 가중한 누락
#: response 몫이며 "기대 선량의 0.1 %" 가 아니다. support 절단도 같은 포락
#: 합계 대비 상대 1E-15 이다. 이 기준은 냉각시각별 누락 몫을 묶지 않는다.
#: 관측 사례: Zr96 MT107 / Nb93m, 누락 선원 몫 1.25E-5, 포락 분율의 약 2.3E10 배.
DEFAULT_EPS_SUPP_RESP: float = 1.0e-3


def compute_yield_clipping_metrics(
    yields_full: Sequence[float],
    yields_clipped: Sequence[float],
    *,
    eps_yield: float = DEFAULT_EPS_YIELD,
) -> dict[str, float]:
    r"""Compute the delta_Y / delta_a yield-clipping audit metrics.

    DIAGNOSTIC MEASUREMENT. This function MEASURES the impact
    of a yield clipping / renormalization that has ALREADY been applied
    upstream (if any). It compares the *pre-clip* vector ``yields_full``
    against the *post-clip* vector ``yields_clipped`` and returns the
    normalized L1 deviation. **It does NOT clip, renormalize, or alter
    either input** — both are consumed read-only.

    The impact metric is the boxed quantity

    .. math::

        \delta_Y(E) = \frac{\lVert \mathbf{Y}^{ind}_{\text{post}}(E)
        - \mathbf{Y}^{ind}_{\text{pre}}(E) \rVert_1}
        {\lVert \mathbf{Y}^{ind}_{\text{pre}}(E) \rVert_1}

    when the inputs are independent-yield vectors, and the structurally
    identical

    .. math::

        \delta_a(E) = \frac{\sum_{k,\ell}
        \lvert \bar{a}_{k\ell,\text{post}}(E) - \bar{a}_{k\ell,\text{pre}}(E)
        \rvert}{\sum_{k,\ell} \bar{a}_{k\ell,\text{pre}}(E)}

    when the inputs are source coefficients :math:`\bar{a}`. Because both
    boxed equations are the same normalized-L1-deviation form, this
    function computes that form once and reports it under BOTH keys
    (the caller chooses which physical interpretation applies based on
    what it passed in — yields vs coefficients). The ``flagged`` field
    surfaces the rule ":math:`\delta_a(E) > \epsilon_{\text{yield}}`
    (default 0.5%) 이면 nearest-point 또는 library-level data correction
    으로 대체 권장" — it is a *recommendation flag*, not an applied
    correction.

    Parameters
    ----------
    yields_full : sequence of float
        Pre-clip (full) yield or reference-coefficient vector
        :math:`\mathbf{Y}^{ind}_{\text{pre}}` (or
        :math:`\bar{a}_{\text{pre}}`). Read-only.
    yields_clipped : sequence of float
        Post-clip vector :math:`\mathbf{Y}^{ind}_{\text{post}}` (or
        :math:`\bar{a}_{\text{post}}`). Must have the same length as
        ``yields_full``. Read-only.
    eps_yield : float, optional
        Yield-clipping tolerance :math:`\epsilon_{\text{yield}}` (default
        :data:`DEFAULT_EPS_YIELD` = 0.5%). Used only to set the
        diagnostic ``flagged`` recommendation, never to alter inputs.

    Returns
    -------
    dict[str, float]
        Audit metrics:

        * ``"delta_Y"`` : normalized L1 deviation (yield interpretation).
        * ``"delta_a"`` : normalized L1 deviation (coefficient
          interpretation; numerically equal to ``"delta_Y"`` for the same
          input pair).
        * ``"l1_pre"`` : :math:`\lVert \cdot_{\text{pre}} \rVert_1`
          (denominator; the raw pre-clip L1 norm).
        * ``"l1_abs_diff"`` : :math:`\lVert \text{post} - \text{pre}
          \rVert_1` (numerator).
        * ``"eps_yield"`` : the tolerance used.
        * ``"flagged"`` : ``1.0`` if ``delta_a > eps_yield`` (
          replacement-recommended), else ``0.0``. Diagnostic only — NO
          correction is applied by this function.

    Raises
    ------
    ValueError
        If the two vectors differ in length (no silent truncation /
        zero-fill — the omission/clipping must be auditable, not masked).

    한국어
    ------
    진단 측정. 이미 상류에서 적용된 yield clipping /
    renormalization 의 영향을 *측정* 한다. ``yields_full`` (절단 전) 과
    ``yields_clipped`` (절단 후) 의 정규화 L1 편차를 boxed
    식대로 계산하여 반환할 뿐, 입력을 절단하거나 재정규화하지 않는다.
    ``flagged`` 는 "delta_a > eps_yield 시 대체 권장" 규칙을
    표면화하는 *권고 플래그* 이며 보정을 적용하지 않는다.
    """
    n_full = len(yields_full)
    n_clip = len(yields_clipped)
    if n_full != n_clip:
        raise ValueError(
            "compute_yield_clipping_metrics: yields_full and "
            f"yields_clipped must have equal length (got {n_full} and "
            f"{n_clip}). No silent truncation/zero-fill — a length "
            "mismatch would mask a clipping event (the "
            "diagnostics must be auditable, not silent)."
        )

    # Numerator: L1 of (post - pre). Denominator: L1 of pre.
    # Pure measurement — neither input vector is mutated.
    l1_abs_diff = 0.0
    l1_pre = 0.0
    for y_pre, y_post in zip(yields_full, yields_clipped):
        l1_abs_diff += abs(float(y_post) - float(y_pre))
        l1_pre += abs(float(y_pre))

    # delta = ||post - pre||_1 / ||pre||_1. Guard the degenerate
    # all-zero pre-clip vector: with a zero denominator the only
    # consistent deviation is 0.0 when the difference is also 0.0;
    # a nonzero difference over a zero baseline is reported as an
    # explicit infinity-equivalent flag rather than silently dropped.
    if l1_pre == 0.0:
        delta = 0.0 if l1_abs_diff == 0.0 else float("inf")
    else:
        delta = l1_abs_diff / l1_pre

    flagged = 1.0 if delta > eps_yield else 0.0

    return {
        "delta_Y": delta,
        "delta_a": delta,
        "l1_pre": l1_pre,
        "l1_abs_diff": l1_abs_diff,
        "eps_yield": float(eps_yield),
        "flagged": flagged,
    }


def compute_support_omission_metrics(
    line_coefficients: Mapping[tuple, float],
    response_proxy: Mapping[tuple, float] | None = None, *,
    a_min: float | None = None,
    support_policy: str = "relative_complete_positive_v1",
    relative_cutoff: float = 1.0e-15,
    eps_supp_src: float = DEFAULT_EPS_SUPP_SRC,
    eps_supp_resp: float = DEFAULT_EPS_SUPP_RESP,
) -> dict:
    """Versioned audit; absolute B_omit is not the response fraction.

    None flags are UNEVALUATED, never PASS. Exact dyadic reports distinguish
    positive underflow/overflow from physical zero. Historical absolute a_min
    requires explicit absolute_legacy_v1 policy; no physical values are changed.

    Criterion as implemented
    ------------------------
    ``line_coefficients`` holds the line envelopes a_bar_k, each the maximum
    of the line coefficient a_k(t) over the precompute cooling grid.

    * Support cut (``relative_complete_positive_v1``): line k is kept when
      a_bar_k > ``relative_cutoff`` * sum_k a_bar_k, the sum running over the
      strictly positive envelopes (default cutoff 1E-15). The cut is relative
      to the envelope sum over the cooling grid.
    * ``eps_supp_src`` (default 1E-2) is compared with
      f_omit = sum_omitted a_bar_k / sum_all a_bar_k.
    * ``eps_supp_resp`` (default 1E-3) is compared with the envelope-weighted
      response share sum_omitted a_bar_k G_k / sum_all a_bar_k G_k, with G_k
      from ``response_proxy``; ``flagged_resp`` is None when no proxy is
      given. It is a share of an envelope sum, not "0.1 % of expected dose".
    * Neither cutoff nor threshold bounds the omitted share at an individual
      cooling time t, s(t) = sum_omitted a_k(t) G_k / sum_all a_k(t) G_k.
      s(t) exceeds the envelope share when the kept lines have decayed far
      below their envelopes at t while an omitted line has grown in.
      Observed in a production calculation: root Zr96 MT107, emitter
      Nb93m. The omitted lines hold 5.4851E-16 of the root's envelope sum;
      from 30 d cooling on their source share is 1.25E-5 (1.2489E-5), about
      2.3E10 times that envelope fraction.

    한국어: support 절단과 두 문턱은 모두 냉각 격자에 걸친 포락 합계 대비
    몫이다 (상대 절단 1E-15). eps_supp_resp 는 "기대 선량의 0.1 %" 가 아니며,
    이 기준은 냉각시각별 누락 몫을 묶지 않는다. 관측 사례 Zr96 MT107 / Nb93m:
    누락 선원 몫 1.25E-5, 포락 분율의 약 2.3E10 배.
    """
    from ._d1s_numeric import select_support, response_omission, ratio_exceeds
    selected, record = select_support(line_coefficients, policy=support_policy,
        relative_cutoff=relative_cutoff, a_min=a_min)
    source = record["omitted_fraction"]
    response = response_omission(line_coefficients, response_proxy, selected, eps_supp_resp)
    full, omitted = record["reference"], record["omitted_measure"]
    signed = bool(record["signed_diagnostics"])
    source_flag = None if signed else ratio_exceeds(
        int(source["numerator"]), int(source["denominator"]), eps_supp_src)
    absolute = response["absolute_omitted"]
    return {"f_omit": None if signed else source["value"],
        "B_omit": None if absolute is None else absolute["value"],
        "sum_a_all": full["value"], "sum_a_omitted": omitted["value"],
        "n_omitted": len(line_coefficients)-len(selected), "n_total": len(line_coefficients),
        "a_min": a_min, "support_policy": support_policy, "relative_cutoff": relative_cutoff,
        "eps_supp_src": eps_supp_src, "eps_supp_resp": eps_supp_resp,
        "flagged_src": source_flag, "flagged_resp": response["flagged"],
        "source_status": "SIGNED_UNEVALUATED" if signed else record["status"],
        "response_status": response["status"], "response_fraction": response["fraction"],
        "support_record": record, "response_record": response,
        "B_omit_units": "line_envelope_times_response_proxy",
        "normalization_definition": "omitted_response_over_complete_response"}


def compute_library_sensitivity_decomposition(*args, **kwargs):
    r"""First-order library-sensitivity dose decomposition (consumer hook).

    SKELETON ONLY. This is the benchmark and V&V consumer hook for the
    first-order fractional sensitivity expression

    .. math::

        \frac{\Delta D}{D} = \sum_k \frac{D_k}{D}
        \cdot \frac{\Delta RR_k}{RR_k}

    (Eade 2022 §3.2.2 Eq.(5) via first-order linearization). The full
    implementation is a benchmark / V&V deliverable and
    is not provided in this version. This module provides
    only the declared entry point so the audit-log writer and a future
    benchmark consumer can reference a stable symbol.

    Raises
    ------
    NotImplementedError
        Always; the benchmark consumer is not implemented in this version.

    한국어
    ------
    벤치마크·V&V 소비자 hook (골격만). 1차 라이브러리
    민감도 분해식의 진입점만 선언하며, 실제 구현은 벤치마크/V&V
    범위로 이 버전에는 들어 있지 않다.
    """
    raise NotImplementedError(
        "compute_library_sensitivity_decomposition is a benchmark and V&V consumer "
        "hook (skeleton only). The library-sensitivity decomposition "
        "is not implemented in this version."
    )


def write_method_f_audit_log(
    precompute_table: 'PrecomputeTable',
    output_path,
    *,
    fy_library_sha: str | None = None,
    chain_xml_sha: str | None = None,
    energy_grid_manifest: str | None = None,
    branch_correction_case: str | None = None,
    runtime_energy_envelope: Mapping[str, object] | None = None,
) -> dict:
    r"""Write the Method F per-run JSON audit log.

    SERIALIZATION ONLY. Reads the
    :class:`~openmc.deplete.d1s_method_f_precompute.PrecomputeTable` and
    its ``diagnostics`` / ``provenance`` dataclasses and writes a
    JSON-serializable audit record to ``output_path``. **It mutates
    NOTHING in the precompute table** — every value written is read
    verbatim (parent/product/bin identity preserved). The function is the
    provenance + auditability surface of the Method F audit.

    The audit log captures:

    * precompute timestamp + determinism (from provenance);
    * FY library SHA (caller-supplied — ENDF/B-VIII.0 NFY) and chain XML
      SHA (caller-supplied);
    * energy-grid manifest (CCFE-709 by default) + the precompute energy
      grid in eV;
    * per-(alpha, E_q) support-omission census: ``f_omit`` (from the precompute
      diagnostics, source-strength), ``B_omit`` (placeholder ``None``
      surfaced explicitly), counts of full vs supported (K, L) bins,
      negative-yield counts;
    * per-(alpha, E_q) yield-clipping placeholder (``delta_Y`` / ``delta_a``
      — the precompute leaves these ``None``; this module records that no upstream clip was
      measured, NOT a fabricated value);
    * branch-correction Case (from ``detect_branch_correction_case`` /
      ``report_branch_correction_case``);
    * runtime energy envelope (out-of-grid interpolation census of the yield interpolation).

    Parameters
    ----------
    precompute_table : PrecomputeTable
        The precompute output (read-only).
    output_path : path-like
        Destination JSON file path.
    fy_library_sha : str, optional
        SHA-256 of the fission-yield library used (ENDF/B-VIII.0 NFY).
        ``None`` is recorded verbatim as ``null`` (not fabricated).
    chain_xml_sha : str, optional
        SHA-256 of the depletion chain XML. ``None`` recorded as ``null``.
    energy_grid_manifest : str, optional
        Identifier of the response energy-group structure (default
        ``"CCFE-709"`` recorded when ``None``).
    branch_correction_case : str, optional
        The branch-correction case label (e.g. ``"analog"``). ``None`` recorded as
        ``null`` (the caller may instead derive it via
        :func:`detect_branch_correction_case`).
    runtime_energy_envelope : mapping, optional
        Out-of-grid interpolation census of the yield interpolation (e.g. ``{"out_of_grid":
        0}``). ``None`` recorded as ``null``.

    Returns
    -------
    dict
        The JSON-serializable audit record that was written (returned for
        in-process inspection / testing).

    Raises
    ------
    AttributeError
        If ``precompute_table`` lacks the expected ``diagnostics`` /
        ``provenance`` attributes (fail-fast rather than silently writing
        an incomplete log).

    한국어
    ------
    Method F 실행별 JSON 감사 로그 작성 (직렬화 전용).
    precompute 테이블의 diagnostics/provenance 를 그대로 읽어 감사
    레코드를 기록할 뿐, 테이블 값을 변경하지 않는다 (parent/product/bin
    동일성 보존). FY 라이브러리 SHA, chain XML SHA, energy-grid manifest,
    per-(alpha, E_q) f_omit/B_omit/delta_Y/delta_a, 분기보정 Case,
    runtime energy envelope 를 포함.
    """
    diagnostics = getattr(precompute_table, "diagnostics", None)
    provenance = getattr(precompute_table, "provenance", None)
    if diagnostics is None or provenance is None:
        raise AttributeError(
            "write_method_f_audit_log: precompute_table must expose "
            "'diagnostics' and 'provenance' attributes (PrecomputeTable "
            "contract). Refusing to write an incomplete audit log."
        )

    # Per-(alpha, E_q) census. The diagnostics dicts are keyed by
    # (alpha_name, E_q_eV) tuples; JSON cannot key on tuples, so each
    # record is serialized as a list entry preserving the tuple identity
    # verbatim (no aggregation, no renormalization).
    per_channel = _serialize_per_channel_diagnostics(diagnostics)

    record = {
        "schema": "openmc.d1s_method_f.audit_log/v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": {
            "precompute_timestamp_utc": getattr(provenance, "timestamp_utc", ""),
            "determinism": getattr(provenance, "determinism", "deterministic"),
            "chain_file": getattr(provenance, "chain_file", None),
            "energy_grid_source": getattr(
                provenance, "energy_grid_source", None
            ),
            "a_min": getattr(provenance, "a_min", None),
            "support_policy": getattr(provenance, "support_policy", "absolute_legacy_v1"),
            "relative_cutoff": getattr(provenance, "relative_cutoff", None),
            "cram_solver": getattr(provenance, "cram_solver", None),
            "mpi_rank0": getattr(provenance, "mpi_rank0", None),
            "t_irr_s": getattr(provenance, "t_irr_s", None),
            "n_cooling_times": getattr(provenance, "n_cooling_times", None),
            "n_parents": getattr(provenance, "n_parents", None),
            "n_chain_nuclides": getattr(provenance, "n_chain_nuclides", None),
            "fy_library_sha": fy_library_sha,
            "chain_xml_sha": chain_xml_sha,
        },
        "energy_grid": {
            "manifest": (
                "CCFE-709" if energy_grid_manifest is None
                else energy_grid_manifest
            ),
            "energy_grid_eV": [
                float(e) for e in getattr(precompute_table, "energy_grid_eV", [])
            ],
            "cooling_times_s": [
                float(t) for t in getattr(precompute_table, "cooling_times_s", [])
            ],
        },
        "branch_correction": {
            # Surfaced from the branch-correction detector; not computed here (audit-only boundary).
            "case": branch_correction_case,
            "factor": ANALOG_BRANCH_CORRECTION_FACTOR,
            "non_analog_status": "DEFERRED",
        },
        "runtime_energy_envelope": (
            dict(runtime_energy_envelope)
            if runtime_energy_envelope is not None else None
        ),
        "support_omission_thresholds": {
            "eps_supp_src": DEFAULT_EPS_SUPP_SRC,
            "eps_supp_resp": DEFAULT_EPS_SUPP_RESP,
        },
        "yield_clipping_thresholds": {
            "eps_yield": DEFAULT_EPS_YIELD,
        },
        "parents": list(getattr(precompute_table, "parents", [])),
        "per_channel": per_channel,
        "global_census": {
            "missing_decay_photon_data": list(
                getattr(diagnostics, "missing_decay_photon_data", [])
            ),
            "stable_terminals_excluded": list(
                getattr(diagnostics, "stable_terminals_excluded", [])
            ),
        },
    }

    if getattr(precompute_table, 'schema_version', 0) == 1:
        history = precompute_table.history
        record['unified'] = {
            'schema_version': 1, 'key_arity': 5, 'group_arity': 3,
            'basis_id': precompute_table.basis_id, 'history_mode': history.mode,
            'scope_id': history.scope_id, 'history_status': history.status,
            'event_representation': history.event_representation,
            'source_records': history.source_records,
            'normalization_status': 'NEEDS_VERIFICATION',
        }
        # Schema 1 records no factor value; the contract names the banked ratio.
        record['branch_correction'] = {
            'case': branch_correction_case, 'factor': None,
            'non_analog_status': 'NEEDS_RUNTIME_EVIDENCE',
            'contract': 'E20/E21/E57: physical reaction factor / proposal probability',
        }

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, sort_keys=True)

    return record


def _serialize_per_channel_diagnostics(diagnostics) -> list[dict]:
    """Serialize the per-(alpha, E_q) diagnostics census to a list.

    DIAGNOSTIC READ-ONLY. Each diagnostics dict is keyed by
    ``(alpha_name, E_q_eV)``; this helper merges them into one list of
    per-channel records WITHOUT aggregating or renormalizing any value.
    ``None`` placeholders (``b_omit_response``, ``yield_clipping_placeholder``)
    are written as JSON ``null`` verbatim — this module does NOT fabricate a value
    where the precompute deliberately left one absent.

    한국어: per-(alpha, E_q) 진단을 리스트로 직렬화 (읽기 전용). None
    placeholder 는 null 로 그대로 기록하며 값을 날조하지 않는다.
    """
    support_policy = getattr(diagnostics, "support_policy", {}) or {}
    f_omit_source = getattr(diagnostics, "f_omit_source", {}) or {}
    b_omit_response = getattr(diagnostics, "b_omit_response", {}) or {}
    yield_clip = getattr(diagnostics, "yield_clipping_placeholder", {}) or {}
    n_lines_full = getattr(diagnostics, "n_lines_full", {}) or {}
    n_lines_supported = getattr(diagnostics, "n_lines_supported", {}) or {}
    n_negative_yields = getattr(diagnostics, "n_negative_yields", {}) or {}

    # Union of all channel keys (some dicts may be sparse).
    keys: set = set()
    for d in (
        f_omit_source, b_omit_response, yield_clip,
        n_lines_full, n_lines_supported, n_negative_yields, support_policy,
    ):
        keys.update(d.keys())

    records: list[dict] = []
    for key in sorted(keys, key=_channel_sort_key):
        alpha_name, e_q = _split_channel_key(key)
        identity = ({"root_key": list(key), "reaction_mt": key[1],
                     "incident_bin": key[2]}
                    if isinstance(key, tuple) and len(key) == 3 else {})
        records.append({
            **identity,
            "parent": alpha_name,
            "energy_eV": e_q,
            "support_policy": _jsonify(support_policy.get(key)),
            "f_omit_source": _jsonify(f_omit_source.get(key)),
            "b_omit_response": _jsonify(b_omit_response.get(key)),
            "yield_clipping_placeholder": _jsonify(yield_clip.get(key)),
            "n_lines_full": _jsonify(n_lines_full.get(key)),
            "n_lines_supported": _jsonify(n_lines_supported.get(key)),
            "n_negative_yields": _jsonify(n_negative_yields.get(key)),
        })
    return records


def _channel_sort_key(key):
    """Deterministic sort key for a ``(alpha_name, E_q_eV)`` channel key."""
    alpha_name, e_q = _split_channel_key(key)
    if isinstance(key, tuple) and len(key) == 3:
        return (str(key[0]), int(key[1]), float(key[2]))
    return (str(alpha_name), -1, float(e_q) if e_q is not None else float("-inf"))


def _split_channel_key(key) -> tuple:
    """Split a channel key into ``(alpha_name, E_q_eV)``.

    The diagnostics keys are ``(alpha_name, E_q_eV)`` 2-tuples. A
    non-tuple key (defensive) is returned as ``(str(key), None)``.
    """
    if isinstance(key, tuple) and len(key) == 3:
        return key[0], None  # incident bin is not energy [eV]; 입사 구간을 에너지로 재표식하지 않음.
    if isinstance(key, tuple) and len(key) == 2:
        return key[0], key[1]
    return str(key), None


def _jsonify(value):
    """Convert a diagnostics value to a JSON-native type, preserving None.

    Floats/ints pass through; ``None`` (placeholder) is preserved as
    ``None`` (-> JSON ``null``) — this module does NOT fabricate a value. numpy
    scalars (if present) are coerced to Python float/int.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value
    # numpy scalar or other numeric: coerce via float() defensively.
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


#: Branch-correction conditioning case labels.
#: 한국어: 분기보정 conditioning case 라벨.
BRANCH_CORRECTION_CASES = ("analog", "A.i", "A.ii", "A.iii")

#: Audit constant 1.0, reported by report_branch_correction_case and written
#: as the factor of a schema-0 audit log. The banking does not read it; it
#: applies C = sigma_f/sigma_t at every collision with a fissionable nuclide
#: (src/method_f_banking.cpp). 한국어: 보고용 감사 상수 1.0 (banking 은 이
#: 값을 읽지 않고 C = sigma_f/sigma_t 를 적용).
ANALOG_BRANCH_CORRECTION_FACTOR = 1.0


def detect_branch_correction_case(model):
    """Detect the branch-correction conditioning Case for ``model``.

    BRANCH-CORRECTION AUDIT SCAFFOLD. Inspects the model's collision-sampler /
    variance-reduction settings and returns a *diagnostic* conditioning
    case label: ``'analog'`` for the OpenMC default model (no survival
    biasing, no weight windows) and ``'A.ii'`` when survival biasing or
    weight windows are on. The label applies no factor; the banking
    (src/method_f_banking.cpp) applies the branch correction
    ``C = sigma_f/sigma_t`` whichever label is returned here.

    Collision-sampler conditioning audit, with the branch correction defined
    as the physical probability over the proposal probability, ``C = P^phys / q``:

    - Nuclide selection: OpenMC ``sample_nuclide`` (``src/physics.cpp:L494``) selects
      the collision nuclide by analog CDF inversion over partial
      macroscopic total cross sections, so the nuclide-selection
      probability equals the physical probability
      ``q_alpha = N_alpha*sigma_t,alpha / Sigma_t = P_alpha^phys`` and
      the nuclide-level correction ``C_alpha = 1``. There is NO host
      nuclide-selection biasing mechanism in OpenMC v0.15.3, so Case
      A.iii (biased nuclide selection) cannot arise from the default
      transport path.
    - Fission branch: the banking site is entered at every collision with a
      fissionable nuclide whose ``sigma_f > 0`` (``sample_neutron_reaction``,
      before ``absorption``), so ``q_{f|alpha} = 1`` while the physical
      probability is ``P_{f|alpha}^phys = sigma_{f,alpha}/sigma_{t,alpha}``;
      hence ``C_{f|alpha} = sigma_{f,alpha}/sigma_{t,alpha}``.
    - Survival biasing: it reduces the *neutron* weight AFTER the
      fission-site / banking point, so the decay photon is born at the
      full pre-absorption ``w_n`` and the factor is the same.

    Combined with ``C_alpha = 1``: ``C = sigma_f/sigma_t`` and
    ``w_n^eff = w_n * sigma_f/sigma_t`` at the banking site.

    Diagnostic labelling (no factor applied — audit-scaffold
    boundary): if the model enables variance reduction (survival
    biasing and/or weight windows), the host weight is biased, and the
    fission-banking conditioning at the banking site is still the one
    above. This function returns ``'analog'`` for the
    fully-analog default and surfaces a diagnostic ``'A.ii'`` label only
    when VR is active; ``prepare_fission_dose_tallies`` refuses to build
    dose tallies for a model labelled ``'A.ii'``.

    No label enters the banking weight. The banking computes ``C`` from the
    cross sections of each collision: ``C = sigma_f/sigma_t`` with a legacy
    (schema-0) table, and ``kappa / q = (sigma_f/sigma_t) / 1`` with a
    unified (schema-1) table, where the one fission option is enumerated
    with proposal probability ``q = 1``.

    Parameters
    ----------
    model : openmc.Model or openmc.Settings or None
        The model (or its ``settings``) whose collision-sampler /
        variance-reduction configuration is inspected. ``None`` is
        treated as the fully-analog default (returns ``'analog'``).

    Returns
    -------
    str
        One of :data:`BRANCH_CORRECTION_CASES`. For the default OpenMC
        model returns ``'analog'``.

    한국어
    ------
    분기보정 감사 스캐폴드. 모델의 충돌 표본 / 분산저감 설정을 검사하여
    *진단용* conditioning case 라벨을 반환. OpenMC 기본 모델 (survival
    biasing / weight window 미사용) 은 ``'analog'``, 사용 시 ``'A.ii'`` 를
    반환하며, 라벨은 인자를 적용하지 않는다. banking 은 라벨과 무관하게
    C = sigma_f/sigma_t 를 적용한다 (핵분열성 핵종과의 모든 충돌에서).
    """
    settings = _resolve_settings(model)
    if settings is None:
        # No settings supplied → fully-analog default.
        return "analog"

    survival_biasing = bool(getattr(settings, "survival_biasing", False))
    weight_windows = getattr(settings, "weight_windows", None)
    weight_windows_on = getattr(settings, "weight_windows_on", None)
    weight_window_generators = getattr(
        settings, "weight_window_generators", None
    )

    ww_active = bool(weight_windows) or bool(weight_window_generators)
    # ``weight_windows_on`` may be None (unset) → treat as "on if windows
    # are present"; an explicit False disables them.
    if weight_windows_on is False:
        ww_active = bool(weight_window_generators)

    if not survival_biasing and not ww_active:
        # No survival biasing and no weight windows → label 'analog'; the
        # banking factor C = sigma_f/sigma_t does not depend on the label.
        return "analog"

    # Variance reduction is active. The decay photon is still banked at the
    # full pre-absorption w_n with C = sigma_f/sigma_t; we surface the
    # diagnostic 'A.ii' label, which prepare_fission_dose_tallies refuses.
    # NOTE: this is a DIAGNOSTIC label only — the banking weight takes no
    # factor from it; the banking applies C = sigma_f/sigma_t with or
    # without variance reduction.
    return "A.ii"


def _resolve_settings(model):
    """Return the ``openmc.Settings`` object from ``model`` (or None).

    Accepts an ``openmc.Model`` (uses ``model.settings``), a bare
    ``openmc.Settings`` (returned as-is via duck typing on the
    ``survival_biasing`` attribute), or ``None``.

    한국어: model 에서 Settings 객체를 추출 (Model / Settings / None 허용).
    """
    if model is None:
        return None
    # openmc.Model exposes ``.settings``; a bare Settings has
    # ``survival_biasing`` directly.
    settings = getattr(model, "settings", None)
    if settings is not None:
        return settings
    if hasattr(model, "survival_biasing"):
        return model
    return None


def audit_unified_reduction(batch_scores, factors, source_scale, *,
                            structural_support: Mapping,
                            reference_means: Mapping | None = None,
                            representable: bool = True) -> dict:
    """Produce the total reduction with source-zero cells; 총합과 영의 구분을 함께 생산.

    structural_support is independently precomputed, never inferred from samples.
    Reference R0 and leg NA are separate fields; missing means are never zero.
    """
    import numpy as np
    from .d1s import reduce_unified_batch_scores
    result = reduce_unified_batch_scores(batch_scores, factors, source_scale)
    if set(structural_support) != set(factors.keys) or any(
            not isinstance(v, (bool, np.bool_)) for v in structural_support.values()):
        raise ValueError('Structural support must explicitly cover each full key with a boolean')
    raw = None if batch_scores.scores is None else np.asarray(batch_scores.scores)
    cells = []
    for index, key in enumerate(factors.keys):
        computed = result.per_bin_mean is not None
        support = bool(structural_support[key])
        count = (int(np.count_nonzero(raw[:, index]))
                 if computed and raw is not None and len(raw) > 0 else None)
        defect = None
        if not computed:
            status, mean, std = 'NC', None, None
        else:
            mean = float(result.per_bin_mean[index])
            std = (None if result.per_bin_std_dev is None
                   else float(result.per_bin_std_dev[index]))
            if count is None:
                status = None
                defect = 'MISSING_REALIZATION_COUNTS'
            elif not support and count:
                status = None
                defect = 'STRUCTURAL_INCONSISTENCY'
            elif not support:
                status = 'C0'
            elif count == 0:
                status = 'U0'
            else:
                status = 'V'
        reference = None if reference_means is None else reference_means.get(key)
        if reference is not None and not np.isfinite(reference):
            raise ValueError('Reference mean must be finite or missing')
        comparison = ('NEEDS_SOURCE' if reference is None else
                      'R0' if reference == 0 else 'DEFINED')
        delta = None if mean is None or reference is None else mean-reference
        cells.append({'key': list(key), 'E': computed, 'S': support, 'n': count,
                      'status': status, 'defect': defect, 'mean': mean, 'std_dev': std,
                      'reference_mean': reference, 'difference': delta,
                      'relative_difference': (delta/reference if delta is not None
                                              and reference != 0 else None),
                      'comparison_status': comparison,
                      'representation_status': 'REPRESENTABLE' if representable else 'NA'})
    return {'basis_id': result.basis_id, 'status': result.status,
            'mean': result.mean, 'std_dev': result.std_dev,
            'std_dev_interval': result.std_dev_interval, 'reason': result.reason,
            'normalization_status': result.normalization_status, 'cells': cells}
