"""Candidate and conditional event histories.

Developer: Sunghwan Yun
Institution: KAERI

한국어: 후보 조성으로 사건 이력을 계산하고 루트별 복원률로 정규화한다.
The prescribed-field, decay-only parent model retains reaction-depletion,
recapture, bred-parent-fission and transport-feedback omissions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence
import hashlib
import json
import stat

import numpy as np
import scipy.sparse as sp

from .cram import Cram48Solver

RootKey = tuple[str, int, int]

_ZERO_BINDING_CATEGORIES = frozenset({
    "fixture", "material", "source", "settings", "geometry", "neutron_data",
    "model_source", "candidate_applicability",
})


class EvidenceResolutionError(ValueError):
    """An explicit evidence mapping cannot satisfy the original pinned identity."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {message}")


@dataclass(frozen=True, slots=True, init=False)
class EvidenceResolutionContext:
    """Immutable exact (original path, SHA256) to absolute local path mapping.

    Context is external to histories, certificates and frozen table identities.
    Targets are re-opened and hashed for every validation; no success is cached.
    """
    _entries: tuple[tuple[str, str, str], ...]

    def __init__(self, records: Sequence[Mapping[str, str]]) -> None:
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise EvidenceResolutionError("MALFORMED_CONTEXT", "Expected a sequence of records")
        entries, seen = [], set()
        for record in records:
            if not isinstance(record, Mapping):
                raise EvidenceResolutionError("MALFORMED_CONTEXT", "Expected mapping records")
            original, digest, target = (record.get("original_path"),
                                         record.get("sha256"), record.get("target_path"))
            if (not isinstance(original, str) or not original
                    or not isinstance(digest, str) or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)
                    or not isinstance(target, str) or not target):
                raise EvidenceResolutionError("MALFORMED_CONTEXT", "Invalid original path, SHA256 or target")
            identity = (original, digest)
            if identity in seen:
                raise EvidenceResolutionError("AMBIGUOUS_MAPPING", f"Duplicate exact identity: {original}")
            path = Path(target)
            if "\x00" in target or not path.is_absolute() or ".." in path.parts:
                raise EvidenceResolutionError("INVALID_TARGET", f"Expected absolute local file path: {target}")
            seen.add(identity)
            entries.append((original, digest, target))
        object.__setattr__(self, "_entries", tuple(entries))

    def _check(self, original: str, digest: str) -> None:
        target = next((target for path, sha, target in self._entries
                       if path == original and sha == digest), None)
        if target is None:
            raise EvidenceResolutionError("MISSING_MAPPING", f"No exact identity mapping: {original}")
        path = Path(target)
        try:
            mode = path.stat().st_mode
        except OSError as exc:
            raise EvidenceResolutionError("UNAVAILABLE_TARGET", target) from exc
        if not stat.S_ISREG(mode):
            raise EvidenceResolutionError("INVALID_TARGET", f"Not a regular file: {target}")
        try:
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
        except IsADirectoryError as exc:
            raise EvidenceResolutionError("INVALID_TARGET", target) from exc
        except OSError as exc:
            raise EvidenceResolutionError("UNAVAILABLE_TARGET", target) from exc
        if actual != digest:
            raise EvidenceResolutionError("DIGEST_MISMATCH", f"Original digest mismatch: {original}")


def _check_zero_pin(record: Mapping, *, evidence_context=None) -> None:
    """Check evidence bytes, not the truth or acceptance of a support proof."""
    if not isinstance(record, Mapping):
        raise ValueError("Certified-zero evidence requires a path/SHA256 record")
    path, digest = record.get("path"), record.get("sha256")
    if (not isinstance(path, str) or not path or not isinstance(digest, str)
            or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("Malformed certified-zero evidence pin")
    if evidence_context is not None:
        if type(evidence_context) is not EvidenceResolutionContext:
            raise EvidenceResolutionError("MALFORMED_CONTEXT", "Expected EvidenceResolutionContext")
        evidence_context._check(path, digest)
        return
    try:
        with Path(path).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise ValueError(f"Unavailable certified-zero evidence: {path}") from exc
    if actual != digest:
        raise ValueError(f"Stale certified-zero evidence: {path}")


class HistoryNotReadyError(ValueError):
    """Required source/normalization is unavailable. / 필수 입력 미준비."""


@dataclass
class HistoryInput:
    """Absolute event rates [events/s], scoped before summation.

    한국어: 합산 전 공간 범위와 실제 수송 복원률 [events/s]을 보존한다.
    READY describes full rate input availability, never scientific verification.
    RESPONSE_READY is a typed photon projection with certified null roots whose
    absolute histories/references remain None; it is not full root-restoration readiness.
    """

    mode: str
    scope_id: str
    edges_s: Sequence[float]
    rates_per_s: Mapping[RootKey, Sequence[float] | None] = field(default_factory=dict)
    reference_rates_per_s: Mapping[RootKey, float | None] = field(default_factory=dict)
    source_records: Mapping = field(default_factory=dict)
    event_representation: str = "exogenous"
    status: str = "READY"
    reason: str = ""
    certified_zero_roots: Mapping[RootKey, Mapping] = field(default_factory=dict)
    response_null_roots: Mapping[RootKey, Mapping] = field(default_factory=dict)

    def validated_zero_certificates(self, roots: Sequence[RootKey], *, evidence_context=None) -> dict:
        """Validate the additive zero-domain bindings.

        The caller supplies independently accepted evidence. Hash agreement is
        applicability evidence, never a runtime proof or scientific acceptance.
        """
        certificates = self.certified_zero_roots
        if not isinstance(certificates, Mapping):
            raise ValueError("certified_zero_roots must be a mapping")
        if not certificates:
            return {}
        roots = tuple(roots)
        if not roots or len(set(roots)) != len(roots) or not set(certificates) <= set(roots):
            raise ValueError("Certified-zero roots differ from declared unique roots")
        active = self.source_records.get("zero_production_domain")
        if not isinstance(active, Mapping):
            raise ValueError("NEEDS_SOURCE: active certified-zero domain required")
        edges = _edges(self.edges_s)
        if (active.get("scope_id") != self.scope_id
                or active.get("roots") != [list(root) for root in roots]
                or active.get("edges_s") != edges.tolist()):
            raise ValueError("Certified-zero active root/scope/irradiation mismatch")
        for name in ("fixture_id", "model_revision"):
            if not isinstance(active.get(name), str) or not active[name]:
                raise ValueError(f"Certified-zero domain requires {name}")
        conditions = active.get("conditions")
        if (not isinstance(conditions, (list, tuple)) or not conditions
                or any(not isinstance(value, str) or not value for value in conditions)):
            raise ValueError("Certified-zero model conditions are required")
        bindings = active.get("bindings")
        if not isinstance(bindings, Mapping) or not _ZERO_BINDING_CATEGORIES <= set(bindings):
            raise ValueError("Certified-zero domain is missing required bindings")
        for records in bindings.values():
            if not isinstance(records, (list, tuple)) or not records:
                raise ValueError("Certified-zero binding categories must be nonempty")
            for record in records:
                _check_zero_pin(record, evidence_context=evidence_context)
        for root, certificate in certificates.items():
            if (not isinstance(certificate, Mapping)
                    or certificate.get("schema") != "d1sf.certified_zero.v1"
                    or certificate.get("kind") != "source_model_unreachable"
                    or certificate.get("root") != list(root)
                    or certificate.get("domain") != active):
                raise ValueError("Certified-zero certificate/root/domain mismatch")
            _check_zero_pin(certificate.get("proof"), evidence_context=evidence_context)
            _check_zero_pin(certificate.get("definition"), evidence_context=evidence_context)
            # Canonical serializability is required by the frozen normalization.
            json.dumps(certificate, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return dict(certificates)

    def validated_response_null_certificates(self, roots: Sequence[RootKey], *, evidence_context=None) -> dict:
        """Photon projection only; rates/reference/inventory remain UNKNOWN.

        File identities and active applicability are checked here. Precompute and
        marshal additionally validate the actual complete stable-seed operator.
        """
        certificates = self.response_null_roots
        if not isinstance(certificates, Mapping):
            raise ValueError("response_null_roots must be a mapping")
        if not certificates:
            return {}
        roots = tuple(roots)
        if (not roots or len(set(roots)) != len(roots)
                or not set(certificates) <= set(roots)
                or set(certificates) & set(self.certified_zero_roots)):
            raise ValueError("Response-null root partition is invalid")
        active = self.source_records.get("response_null_domain")
        if (not isinstance(active, Mapping)
                or active.get("scope_id") != self.scope_id
                or active.get("roots") != [list(r) for r in roots]
                or active.get("edges_s") != _edges(self.edges_s).tolist()
                or active.get("model") != "fixed_decay_only_nonfeedback"
                or active.get("zero_root_kernel_initial_condition") is not True
                or active.get("complete_pre_cutoff_decay_photon_response") is not True):
            raise ValueError("Response-null active domain/model/history mismatch")
        for name in ("fixture_id", "model_revision", "response_scope_id"):
            if not isinstance(active.get(name), str) or not active[name]:
                raise ValueError(f"Response-null domain requires {name}")
        times = np.asarray(active.get("cooling_times_s"), dtype=float)
        if times.ndim != 1 or not len(times) or not np.all(np.isfinite(times)) or np.any(times < 0):
            raise ValueError("Response-null cooling scope required")
        bindings = active.get("bindings")
        required = _ZERO_BINDING_CATEGORIES | {"chain", "operator", "seed", "emission", "response"}
        if not isinstance(bindings, Mapping) or not required <= set(bindings):
            raise ValueError("Response-null domain is missing complete applicability bindings")
        for records in bindings.values():
            if not isinstance(records, (list, tuple)) or not records:
                raise ValueError("Response-null binding categories must be nonempty")
            for record in records:
                _check_zero_pin(record, evidence_context=evidence_context)
        for root, certificate in certificates.items():
            if (not isinstance(certificate, Mapping)
                    or certificate.get("schema") != "d1sf.response_null.v1"
                    or certificate.get("kind") != "complete_decay_photon_response_null"
                    or certificate.get("root") != list(root)
                    or certificate.get("domain") != active
                    or not isinstance(certificate.get("kernel"), Mapping)):
                raise ValueError("Response-null certificate/root/domain/kernel mismatch")
            for name in ("proof", "review", "definition"):
                _check_zero_pin(certificate.get(name), evidence_context=evidence_context)
            json.dumps(certificate, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return dict(certificates)

    def shapes(self, roots: Sequence[RootKey], *, evidence_context=None) -> dict[RootKey, np.ndarray | None]:
        """Validate and divide each rate by its own restored rate.

        한국어: 전체 핵분열률 대신 각 루트의 실제 복원률로 나눈다.
        """
        if self.status not in {"READY", "RESPONSE_READY"}:
            raise HistoryNotReadyError(f"NOT_READY: {self.status}: {self.reason}")
        if self.mode not in {"predictive", "reference_supplied", "constant_regression"}:
            raise ValueError("Unknown history mode")
        if not self.scope_id or not self.source_records:
            raise HistoryNotReadyError("NOT_READY: scope and source records required")
        if self.event_representation != "exogenous":
            raise ValueError("This kernel requires disjoint exogenous events")
        edges = _edges(self.edges_s)
        certificates = self.validated_zero_certificates(roots, evidence_context=evidence_context)
        response_null = self.validated_response_null_certificates(roots, evidence_context=evidence_context)
        if bool(response_null) != (self.status == "RESPONSE_READY"):
            raise ValueError("Response-null histories require explicit RESPONSE_READY scope")
        if (certificates or response_null) and (set(self.rates_per_s) != set(roots)
                             or set(self.reference_rates_per_s) != set(roots)):
            raise ValueError("Certified-zero history must retain the complete root set")
        out = {}
        for root in roots:
            if root not in self.rates_per_s or root not in self.reference_rates_per_s:
                raise HistoryNotReadyError(f"NOT_READY: missing rates/scale for {root}")
            if root in response_null:
                if self.rates_per_s[root] is not None or self.reference_rates_per_s[root] is not None:
                    raise ValueError(f"Response-null unresolved rates/reference must remain None: {root}")
                out[root] = None  # UNKNOWN, never an invented zero shape.
                continue
            if self.rates_per_s[root] is None or self.reference_rates_per_s[root] is None:
                raise HistoryNotReadyError(f"NOT_READY: unresolved ordinary root {root}")
            rates = np.asarray(self.rates_per_s[root], dtype=float)
            ref = float(self.reference_rates_per_s[root])  # [events/s]
            if rates.shape != (len(edges) - 1,) or not np.all(np.isfinite(rates)):
                raise ValueError(f"Invalid rate array for {root}")
            if root in certificates:
                if ref != 0.0 or np.any(rates != 0.0):
                    raise ValueError(f"Certified-zero rate/reference contradiction for {root}")
                # The certified zero is a separate definition, never a 0/0 quotient.
                out[root] = np.zeros_like(rates)
                continue
            if np.any(rates < 0) or not np.isfinite(ref) or ref <= 0:
                raise ValueError(f"Invalid physical rate/restored scale for {root}")
            out[root] = rates / ref  # dimensionless
        return out


def _edges(values: Sequence[float]) -> np.ndarray:
    """Check irradiation edges [s]. / 조사 구간 경계 검증."""
    edges = np.asarray(values, dtype=float)
    if (edges.ndim != 1 or len(edges) == 0 or not np.all(np.isfinite(edges))
            or edges[0] != 0 or np.any(np.diff(edges) <= 0)):
        raise ValueError("edges_s must start at zero and strictly increase")
    return edges


def generate_predictive_history(
    initial_inventory_atoms: Mapping[str, float] | None,
    parent_decay_matrix: sp.spmatrix | None,
    candidate_rate_coefficients_per_s: Mapping[RootKey, Sequence[float]] | None,
    edges_s: Sequence[float],
    roots: Sequence[RootKey],
    reference_rates_per_s: Mapping[RootKey, float],
    source_records: Mapping,
    *, certified_zero_roots: Mapping[RootKey, Mapping] | None = None,
    response_null_roots: Mapping[RootKey, Mapping] | None = None,
) -> HistoryInput:
    """Compute candidate segment-start rates with CRAM48.

    Mapping insertion order defines the explicit parent matrix basis, checked
    against source_records['parent_basis']; coefficients are events/(atom*s).
    source_records binds scope_id, producer_path, producer_revision, inputs
    (path/hash records), units and origin='candidate'. No reference trajectory
    is an input. Rates are held constant within each supplied segment.
    한국어: 후보 초기 조성을 붕괴 전파하고 구간 시작 조성에 반응계수를 곱한다.
    """
    records = dict(source_records or {})
    result = HistoryInput("predictive", records.get("scope_id", ""), edges_s,
                          reference_rates_per_s=reference_rates_per_s,
                          source_records=records,
                          certified_zero_roots={} if certified_zero_roots is None else certified_zero_roots,
                          response_null_roots={} if response_null_roots is None else response_null_roots,
                          status="RESPONSE_READY" if response_null_roots else "READY")
    required = ("scope_id", "producer_path", "producer_revision", "inputs",
                "units", "parent_basis")
    if (initial_inventory_atoms is None or parent_decay_matrix is None
            or candidate_rate_coefficients_per_s is None
            or any(not records.get(key) for key in required)):
        result.status, result.reason = "NEEDS_SOURCE", "Missing candidate composition/operator/coefficients/provenance"
        return result
    if records.get("origin") != "candidate":
        raise ValueError("Predictive history requires candidate-origin data")
    if records["units"] != {"inventory": "atoms", "coefficient": "1/s", "rate": "events/s"}:
        raise ValueError("Candidate history units are not bound")
    names = tuple(initial_inventory_atoms)
    if tuple(records["parent_basis"]) != names or not names:
        raise ValueError("Parent matrix basis does not match inventory order")
    edges = _edges(edges_s)
    matrix = sp.csr_matrix(parent_decay_matrix, dtype=float)
    population = np.array(list(initial_inventory_atoms.values()), dtype=float)
    if (matrix.shape != (len(names), len(names))
            or not np.all(np.isfinite(matrix.data))
            or not np.all(np.isfinite(population)) or np.any(population < 0)):
        raise ValueError("Invalid parent operator or initial composition")
    roots = tuple(roots)
    if not roots or len(set(roots)) != len(roots):
        raise ValueError("A nonempty unique root set is required")
    certificates = result.validated_zero_certificates(roots)
    response_null = result.validated_response_null_certificates(roots)
    rates = {}
    coeffs = {}
    for root in roots:
        if (root[0] not in names or root not in candidate_rate_coefficients_per_s
                or root not in reference_rates_per_s):
            result.status, result.reason = "NEEDS_SOURCE", f"Missing candidate data for {root}"
            return result
        if root in response_null:
            if candidate_rate_coefficients_per_s[root] is not None or reference_rates_per_s[root] is not None:
                raise ValueError(f"Response-null coefficient/reference must remain UNKNOWN: {root}")
            rates[root] = None
            continue
        coeff = np.asarray(candidate_rate_coefficients_per_s[root], dtype=float)
        if (coeff.shape != (len(edges)-1,) or not np.all(np.isfinite(coeff))
                or np.any(coeff < 0)):
            raise ValueError(f"Invalid candidate coefficients for {root}")
        if root in certificates and np.any(coeff != 0.0):
            raise ValueError(f"Certified-zero coefficient contradiction for {root}")
        coeffs[root] = coeff
        rates[root] = np.empty(len(edges)-1)
    for segment, dt in enumerate(np.diff(edges)):
        for root in roots:
            if root in response_null:
                continue
            rates[root][segment] = population[names.index(root[0])] * coeffs[root][segment]
        # The parent operator contains decay events only; exogenous reaction
        # production below is not inserted into it a second time.
        population = np.asarray(Cram48Solver(matrix, population, dt), dtype=float)
        if not np.all(np.isfinite(population)) or np.any(population < 0):
            raise ValueError("Parent propagation produced invalid physical inventory")
    result.rates_per_s = rates
    result.shapes(roots)
    return result
