"""Exact binary64 measure arithmetic for the support preselection and omission measures.

Developer: Sunghwan Yun
Institution: KAERI

No transport dependency. Integer dyadics preserve tiny positive stored measures;
reported dimensional floats carry separate range status. Units belong to callers.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

RELATIVE_SUPPORT_POLICY = "relative_complete_positive_v1"
ABSOLUTE_SUPPORT_POLICY = "absolute_legacy_v1"
DEFAULT_RELATIVE_CUTOFF = 1.0e-15
CDF_ALGORITHM = "exact_dyadic_prefix_rn_even_v1"


def dyadic(value: float) -> tuple[int, int]:
    """Decode a finite nonnegative binary64 without arithmetic rounding."""
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Expected finite nonnegative complete measure")
    numerator, denominator = value.as_integer_ratio()
    return numerator, -(denominator.bit_length() - 1)


def align(terms: Sequence[tuple[int, int]]) -> tuple[list[int], int]:
    """Return exact nonnegative integer terms at a common power of two."""
    exponent = min((e for n, e in terms if n), default=0)
    return [n << (e - exponent) if n else 0 for n, e in terms], exponent


def rn_ratio(numerator: int, denominator: int) -> tuple[float | None, str]:
    """RN-even(numerator/denominator); no overflowing float intermediates."""
    if numerator < 0 or denominator <= 0:
        raise ValueError("Invalid exact nonnegative ratio")
    if numerator == 0:
        return 0.0, "EXACT_ZERO"
    exponent = numerator.bit_length() - denominator.bit_length()
    below = (numerator < (denominator << exponent) if exponent >= 0
             else (numerator << -exponent) < denominator)
    if below:
        exponent -= 1
    step = max(exponent - 52, -1074)
    n, d = ((numerator, denominator << step) if step >= 0
            else (numerator << -step, denominator))
    quotient, remainder = divmod(n, d)
    if 2 * remainder > d or (2 * remainder == d and quotient & 1):
        quotient += 1
    if quotient == 0:
        return None, "POSITIVE_UNDERFLOW"
    try:
        result = math.ldexp(float(quotient), step)
    except OverflowError:
        return None, "OVERFLOW"
    if not math.isfinite(result):
        return None, "OVERFLOW"
    return result, "FINITE"


def measure_report(integer: int, exponent: int) -> dict:
    """Exact dimensional measure and honest optional binary64 projection."""
    n, d = ((integer << exponent, 1) if exponent >= 0
            else (integer, 1 << -exponent))
    value, status = rn_ratio(n, d)
    return {"integer": str(integer), "exponent2": exponent,
            "value": value, "range_status": status}


def ratio_report(numerator: int, denominator: int) -> dict:
    """Dimensionless ratio with exact operands; undefined zero measure is typed."""
    if denominator == 0:
        if numerator:
            raise ValueError("Nonzero omitted measure with zero complete measure")
        return {"value": None, "status": "ZERO_MEASURE_UNEVALUATED",
                "numerator": "0", "denominator": "0"}
    if not 0 <= numerator <= denominator:
        raise ValueError("Omitted measure must lie within the complete measure")
    value, status = rn_ratio(numerator, denominator)
    return {"value": value, "status": status,
            "numerator": str(numerator), "denominator": str(denominator)}


def ratio_exceeds(numerator: int, denominator: int, threshold: float) -> bool | None:
    """Exact strict comparison; equality does not flag and zero is unevaluated."""
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Dimensionless threshold must be finite in [0,1]")
    if denominator == 0:
        if numerator:
            raise ValueError("Nonzero numerator at zero denominator")
        return None
    n, d = threshold.as_integer_ratio()
    return numerator * d > n * denominator


def exact_cdf(weights: Sequence[float], *, allow_zero: bool = False,
              ordered_keys: Sequence | None = None) -> list[float]:
    """Ordered RN-even exact prefixes; positive unrepresentable bins reject.

    Genuine zero terms may have equal prefixes only in the generic schema.
    Empty distributions are handled by the caller, never invented here.
    """
    input_weights = [float(w) for w in weights]
    terms = [dyadic(w) for w in input_weights]
    keys = list(range(len(terms))) if ordered_keys is None else list(ordered_keys)
    if len(keys) != len(terms):
        raise ValueError("CDF ordered-key count differs from weight count")

    def reject(index, previous, rounded, status):
        value = input_weights[index]
        numerator, denominator = value.as_integer_ratio()
        details = {"index": index, "ordered_key": keys[index],
            "weight_hex": value.hex(), "weight_numerator": str(numerator),
            "weight_denominator": str(denominator),
            "previous_prefix_hex": previous.hex(),
            "current_prefix_hex": None if rounded is None else rounded.hex(),
            "status": status}
        error = ValueError("UNREPRESENTABLE_POSITIVE_CDF_INCREMENT: " + repr(details))
        error.cdf_diagnostic = details
        raise error
    if not terms:
        return []
    if not allow_zero and any(n == 0 for n, _ in terms):
        raise ValueError("Supported CDF requires strictly positive weights")
    integers, _ = align(terms)
    total = sum(integers)
    if total == 0:
        raise ValueError("CDF has no positive complete measure")
    prefix, previous, result = 0, 0.0, []
    for index, weight in enumerate(integers):
        prefix += weight
        rounded, status = rn_ratio(prefix, total)
        if rounded is None or not math.isfinite(rounded) or not 0 <= rounded <= 1:
            reject(index, previous, rounded, status)
        if (weight and rounded <= previous) or (not weight and rounded != previous):
            reject(index, previous, rounded, "COLLAPSED_OR_NONMONOTONE_PREFIX")
        result.append(rounded)
        previous = rounded
    if result[-1] != 1.0:
        raise ValueError("CDF exact endpoint invariant failed")
    return result


def select_support(values: Mapping, *, policy: str = RELATIVE_SUPPORT_POLICY,
                   relative_cutoff: float = DEFAULT_RELATIVE_CUTOFF,
                   a_min: float | None = None) -> tuple[list, dict]:
    """Full positive preselection reference, exact comparisons and metadata.

    Signed envelopes remain diagnostics, never positive sampling measures.
    Nonfinite envelopes anywhere invalidate the complete distribution.
    """
    keys = list(values)
    data = [float(values[k]) for k in keys]
    if any(not math.isfinite(v) for v in data):
        raise ValueError("Nonfinite envelope in complete support input")
    terms = [dyadic(v) if v > 0 else (0, 0) for v in data]
    integers, exponent = align(terms)
    total = sum(integers)
    if policy == RELATIVE_SUPPORT_POLICY:
        if a_min is not None:
            raise ValueError("Explicit a_min requires support_policy='absolute_legacy_v1'; use relative_cutoff")
        cutoff = float(relative_cutoff)
        if not math.isfinite(cutoff) or not 0 <= cutoff <= 1:
            raise ValueError("relative_cutoff must be finite in [0,1]")
        t, u = cutoff.as_integer_ratio()
        chosen = [bool(v > 0 and w * u > t * total) for v, w in zip(data, integers)]
        boundary = measure_report(total * t, exponent - (u.bit_length() - 1))
    elif policy == ABSOLUTE_SUPPORT_POLICY:
        if a_min is None or not math.isfinite(a_min) or a_min < 0:
            raise ValueError("Explicit legacy absolute support requires finite a_min >= 0")
        cutoff = float(a_min)
        chosen = [v > cutoff for v in data]
        boundary = measure_report(*dyadic(cutoff))
    else:
        raise ValueError("Unknown versioned support policy")
    omitted = sum(w for w, keep in zip(integers, chosen) if not keep)
    selected = [k for k, keep in zip(keys, chosen) if keep]
    metadata = {"policy": policy, "cutoff": cutoff,
        "reference": measure_report(total, exponent),
        "reference_units": "same_as_line_envelope", "effective_boundary": boundary,
        "status": "DEFINED" if total else "NO_POSITIVE_REFERENCE",
        "complete_keys": keys, "selected_keys": selected,
        "complete_envelopes": data,
        "signed_diagnostics": [(k, v) for k, v in zip(keys, data) if v < 0],
        "omitted_measure": measure_report(omitted, exponent),
        "omitted_fraction": ratio_report(omitted, total),
        "reference_definition": "complete_strictly_positive_preselection_envelopes"}
    return selected, metadata


def response_omission(values: Mapping, proxy: Mapping | None, selected: Sequence,
                      threshold: float) -> dict:
    """Exact product sums; absolute B_omit is distinct from its fraction."""
    if proxy is None:
        return {"status": "UNAVAILABLE", "fraction": None, "flagged": None,
                "absolute_omitted": None, "absolute_full": None}
    if any(k not in proxy for k in values):
        raise ValueError("response_proxy is missing a complete-measure key")
    data = [(float(v), float(proxy[k])) for k, v in values.items()]
    if any(not math.isfinite(v) or v < 0 for pair in data for v in pair):
        return {"status": "SIGNED_OR_NONFINITE_UNEVALUATED", "fraction": None,
                "flagged": None, "absolute_omitted": None, "absolute_full": None,
                "diagnostic_rows": [(k, values[k], proxy[k]) for k in values]}
    products = []
    for a, b in data:
        m, e = dyadic(a)
        n, f = dyadic(b)
        products.append((m * n, e + f))
    integers, exponent = align(products)
    selected = set(selected)
    if not selected <= set(values):
        raise ValueError("Selected keys are outside complete response input")
    total = sum(integers)
    omitted = sum(w for k, w in zip(values, integers) if k not in selected)
    fraction = ratio_report(omitted, total)
    return {"status": "DEFINED" if total else "ZERO_RESPONSE_UNEVALUATED",
            "fraction": fraction, "flagged": ratio_exceeds(omitted, total, threshold),
            "absolute_omitted": measure_report(omitted, exponent),
            "absolute_full": measure_report(total, exponent)}
