"""Certified binary64 decay action for the cooling interval.

Developer: Sunghwan Yun
Institution: KAERI

Private, standard-library-only arithmetic used by the unified precompute.
The operator, signed initial inventory and time are exact binary64 inputs.
Ancestor restriction retains every original diagonal loss. No state is clipped.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import (Context, Decimal, DecimalException, MAX_EMAX, MIN_EMIN,
                     ROUND_CEILING, ROUND_FLOOR)
from fractions import Fraction
import math
from typing import Sequence

PRECISIONS = (64, 128, 256, 512, 1024)
MAX_DEGREE = 1024
MAX_SQUARINGS = 4096
MAX_PRODUCTS = 100_000_000
SOLVER = "outward-Decimal-Taylor-squaring+rational-stable2/E10-v2"
TERMINAL_BOUND_ORDER = 8
_D0, _D1, _D2 = Decimal(0), Decimal(1), Decimal(2)
_ZERO = (_D0, _D0)
_ONE = (_D1, _D1)
Interval = tuple[Decimal, Decimal]
Matrix = list[list[Interval]]


class CoolingNumericalConvergenceError(ArithmeticError):
    """Bounded cooling arithmetic could not certify a complete answer."""

    def __init__(self, reason: str, **details: object) -> None:
        self.details = {"reason": reason, **details}
        super().__init__(str(self.details))


@dataclass
class _Work:
    products: int = 0

    def reserve(self, count: int) -> None:
        if self.products + count > MAX_PRODUCTS:
            raise CoolingNumericalConvergenceError(
                "interval product budget", used=self.products, requested=count,
                maximum=MAX_PRODUCTS)
        self.products += count


class _Arithmetic:
    def __init__(self, precision: int, work: _Work) -> None:
        self.down = Context(prec=precision, rounding=ROUND_FLOOR,
                            Emin=MIN_EMIN, Emax=MAX_EMAX)
        self.up = Context(prec=precision, rounding=ROUND_CEILING,
                          Emin=MIN_EMIN, Emax=MAX_EMAX)
        self.work = work

    def add(self, a: Interval, b: Interval) -> Interval:
        return self.down.add(a[0], b[0]), self.up.add(a[1], b[1])

    def mul(self, a: Interval, b: Interval) -> Interval:
        # All signed endpoint products are necessary for inherited signed states.
        return (min(self.down.multiply(x, y) for x in a for y in b),
                max(self.up.multiply(x, y) for x in a for y in b))

    def div_positive(self, a: Interval, b: Decimal) -> Interval:
        return self.down.divide(a[0], b), self.up.divide(a[1], b)

    def matmul(self, a: Matrix, b: Matrix) -> Matrix:
        size = len(a)
        # Count actual nonzero interval products before allocating their result.
        count = sum(sum(x != _ZERO for x in b[k])
                    for row in a for k, value in enumerate(row) if value != _ZERO)
        self.work.reserve(count)
        out = [[_ZERO for _ in range(size)] for _ in range(size)]
        for i, row in enumerate(a):
            for k, value in enumerate(row):
                if value == _ZERO:
                    continue
                for j, right in enumerate(b[k]):
                    if right != _ZERO:
                        out[i][j] = self.add(out[i][j], self.mul(value, right))
        return out


def _reach(seeds: Sequence[int], edges: Sequence[set[int]]) -> set[int]:
    seen = set(seeds)
    todo = list(seen)
    while todo:
        for node in edges[todo.pop()]:
            if node not in seen:
                seen.add(node)
                todo.append(node)
    return seen


def _float_nearest(value: Decimal) -> float:
    """CPython Decimal-to-float uses nearest-even, independent of Context.

    Conversion accepts extreme exponents without constructing binary64
    intermediates. Midpoint, binade, subnormal and overflow cases are tested.
    """
    return float(value)


def _stable_terminal_rounding(
    rows: Sequence[dict[int, Decimal]], block: tuple[int, ...],
    n0: Sequence[Decimal], time: Decimal, target: int,
) -> tuple[float, dict[str, object]] | None:
    """Exact open-cell proof for a two-state stable-terminal action.

    This bounded fallback is used only after the interval precision sequence.
    N_s = C - D exp(-x), D = b*n_p/lambda, C = n_s+D, x=lambda*t.
    For x>0, 0<exp(-x)<8!/x**8. Fraction arithmetic retains the full loss
    lambda and the residual sign, including a limit exactly at a midpoint.
    No proved cell means no result: the original typed failure is retained.
    """
    if len(block) != 2 or target not in block or time <= 0:
        return None
    parent = next(i for i in block if i != target)
    if (rows[target].get(target, _D0) != 0
            or rows[parent].get(target, _D0) != 0
            or rows[parent].get(parent, _D0) >= 0):
        return None
    loss = -Fraction(rows[parent][parent])
    branch = Fraction(rows[target].get(parent, _D0))
    transient = branch * Fraction(n0[parent]) / loss
    limit = Fraction(n0[target]) + transient
    x = loss * Fraction(time)

    def ratio(value: Fraction) -> dict[str, str]:
        return {"numerator": str(value.numerator), "denominator": str(value.denominator)}

    if transient == 0:
        # The original binary64 state is exact, including its signed zero.
        return float(n0[target]), {
            "kind": "exact_rational_zero_transient", "D": ratio(transient),
            "C": ratio(limit), "absolute_error_bound_rational": ratio(Fraction(0))}
    residual_sign = -1 if transient > 0 else 1
    try:
        candidate = float(limit)
    except OverflowError:
        return None

    def cell(value: float) -> tuple[Fraction, Fraction] | None:
        if not math.isfinite(value):
            return None
        previous, following = math.nextafter(value, -math.inf), math.nextafter(value, math.inf)
        if not math.isfinite(previous) or not math.isfinite(following):
            return None
        exact = Fraction.from_float(value)
        return ((Fraction.from_float(previous)+exact)/2,
                (exact+Fraction.from_float(following))/2)

    boundaries = cell(candidate)
    if boundaries is None:
        return None
    lower_cell, upper_cell = boundaries
    if limit == upper_cell and residual_sign > 0:
        candidate = math.nextafter(candidate, math.inf)
    elif limit == lower_cell and residual_sign < 0:
        candidate = math.nextafter(candidate, -math.inf)
    boundaries = cell(candidate)
    if boundaries is None:
        return None
    lower_cell, upper_cell = boundaries
    bound = abs(transient) * math.factorial(TERMINAL_BOUND_ORDER) / x**TERMINAL_BOUND_ORDER
    if residual_sign > 0:
        lower, upper = limit, limit+bound
    else:
        lower, upper = limit-bound, limit
    # Both physical endpoints are OPEN. Equality with a cell boundary therefore
    # still proves a strictly interior finite-time value, independent of parity.
    if lower < lower_cell or upper > upper_cell:
        return None
    if candidate == 0:
        if lower >= 0:
            candidate = 0.0
        elif upper <= 0:
            candidate = -0.0
        else:
            return None  # No sign-preserving underflow without a one-sided proof.
    exact_candidate = Fraction.from_float(candidate)
    error = max(abs(exact_candidate-lower), abs(upper-exact_candidate))
    return candidate, {
        "kind": "exact_rational_open_transient", "C": ratio(limit),
        "D": ratio(transient), "x": ratio(x), "residual_sign": residual_sign,
        "residual_absolute_upper": ratio(bound), "bound_order": TERMINAL_BOUND_ORDER,
        "lower_rational": ratio(lower), "upper_rational": ratio(upper),
        "both_endpoints_open": True, "cell_lower": ratio(lower_cell),
        "cell_upper": ratio(upper_cell), "strict_cell_membership_proved": True,
        "absolute_error_bound_rational": ratio(error)}


def _block_action(rows: Sequence[dict[int, Decimal]], block: tuple[int, ...],
                  n0: Sequence[Decimal], time: Decimal, precision: int,
                  work: _Work) -> tuple[list[Interval], dict[str, object]]:
    size = len(block)
    # A dense k^3 step larger than the entire remaining budget is not allocated.
    if size ** 3 > MAX_PRODUCTS - work.products:
        raise CoolingNumericalConvergenceError("block allocation/work bound",
                                               block_size=size, used=work.products)
    ar = _Arithmetic(precision, work)
    location = {original: local for local, original in enumerate(block)}
    magnitude = _D0
    for original in block:
        total = _D0
        for column, value in rows[original].items():
            if column in location:
                total = ar.up.add(total, value.copy_abs())
        magnitude = max(magnitude, ar.up.multiply(total, time))
    squarings = 0
    half = Decimal('0.5')
    while magnitude > half:
        if squarings >= MAX_SQUARINGS:
            raise CoolingNumericalConvergenceError("squaring budget", precision=precision)
        magnitude = ar.up.divide(magnitude, _D2)
        squarings += 1
    while True:
        scaled_time = ar.div_positive((time, time), Decimal(1 << squarings))
        x = [[ar.mul((rows[i].get(j, _D0),)*2, scaled_time)
              for j in block] for i in block]
        q = _D0
        for row in x:
            total = _D0
            for lo, hi in row:
                total = ar.up.add(total, max(lo.copy_abs(), hi.copy_abs()))
            q = max(q, total)
        if q <= half:
            break
        squarings += 1
        if squarings > MAX_SQUARINGS:
            raise CoolingNumericalConvergenceError("squaring budget", precision=precision)
    term = [[_ONE if i == j else _ZERO for j in range(size)] for i in range(size)]
    total_matrix = [row.copy() for row in term]
    norm_term = _D1
    target = Decimal((0, (1,), -precision))
    tail = _D0
    for degree in range(1, MAX_DEGREE + 1):
        product = ar.matmul(term, x)
        term = [[ar.div_positive(value, Decimal(degree)) for value in row]
                for row in product]
        del product
        for i in range(size):
            for j in range(size):
                total_matrix[i][j] = ar.add(total_matrix[i][j], term[i][j])
        if all(value == _ZERO for row in term for value in row):
            # Exact nilpotence: all subsequent powers vanish, so no tail.
            tail = _D0
            break
        norm_term = ar.up.divide(ar.up.multiply(norm_term, q), Decimal(degree))
        first_omitted = ar.up.divide(ar.up.multiply(norm_term, q), Decimal(degree+1))
        ratio_upper = ar.up.divide(q, Decimal(degree+2))
        denominator_lower = ar.down.subtract(_D1, ratio_upper)
        tail = ar.up.divide(first_omitted, denominator_lower)
        if tail <= target:
            break
    else:
        raise CoolingNumericalConvergenceError("Taylor degree budget", precision=precision,
                                               tail=str(tail), q=str(q))
    # Only graph-proved zero entries avoid the norm remainder enclosure.
    local_forward = [set() for _ in block]
    for i, original in enumerate(block):
        for column, value in rows[original].items():
            if column in location and value != 0 and column != original:
                local_forward[location[column]].add(i)
    for j in range(size):
        reachable = _reach([j], local_forward)
        for i in range(size):
            if i in reachable:
                total_matrix[i][j] = ar.add(total_matrix[i][j], (tail.copy_negate(), tail))
            else:
                total_matrix[i][j] = _ZERO
    del x, term
    for _ in range(squarings):
        total_matrix = ar.matmul(total_matrix, total_matrix)
    work.reserve(size * sum(n0[i] != 0 for i in block))
    result = []
    for row in total_matrix:
        value = _ZERO
        for j, coefficient in enumerate(row):
            initial = n0[block[j]]
            if initial != 0 and coefficient != _ZERO:
                value = ar.add(value, ar.mul(coefficient, (initial, initial)))
        result.append(value)
    return result, {"precision": precision, "degree": degree, "squarings": squarings,
                    "tail": str(tail), "products_used": work.products, "block_size": size}


def cooling_action(indptr: Sequence[int], indices: Sequence[int], data: Sequence[float],
                   n0: Sequence[float], times: Sequence[float], *,
                   audit: bool = False) -> tuple[list[list[float]], list[dict[str, object]]]:
    """Return full-basis cooling inventories [atoms] and optional interval records.

    CSR must be canonical (no repeated columns); time is in seconds, A in 1/s.
    Work limits apply to the entire call, including precision retries and times.
    A failure raises without returning a partially certified result.
    """
    n = len(n0)
    if (len(indptr) != n+1 or indptr[0] != 0 or indptr[-1] != len(data)
            or len(indices) != len(data) or any(b < a for a, b in zip(indptr, indptr[1:]))
            or any(not math.isfinite(float(x)) for x in data)
            or any(not math.isfinite(float(x)) for x in n0)
            or any(not math.isfinite(float(t)) or t < 0 for t in times)):
        raise ValueError("Invalid finite canonical cooling CSR, state or time")
    rows: list[dict[int, Decimal]] = []
    forward, reverse = [set() for _ in range(n)], [set() for _ in range(n)]
    for i in range(n):
        row: dict[int, Decimal] = {}
        for position in range(indptr[i], indptr[i+1]):
            j = int(indices[position])
            if j < 0 or j >= n or j in row:
                raise ValueError("Cooling CSR column invalid or repeated")
            value = Decimal.from_float(float(data[position]))
            row[j] = value
            if i != j and value != 0:
                forward[j].add(i)
                reverse[i].add(j)
        rows.append(row)
    initial = [Decimal.from_float(float(v)) for v in n0]
    active = _reach([i for i, v in enumerate(initial) if v != 0], forward)
    blocks: dict[tuple[int, ...], list[int]] = {}
    for i in sorted(active):
        block = tuple(sorted(_reach([i], reverse) & active))
        blocks.setdefault(block, []).append(i)
    work = _Work()
    results: list[list[float]] = []
    records: list[dict[str, object]] = []
    for time_index, t in enumerate(times):
        if t == 0:
            results.append([float(v) for v in n0])
            if audit:
                records.append({"time_index": time_index, "kind": "exact_initial_copy"})
            continue
        out = [0.0] * n
        time = Decimal.from_float(float(t))
        for block, targets in blocks.items():
            positions = {value: i for i, value in enumerate(block)}
            unresolved = list(targets)
            for precision in PRECISIONS:
                try:
                    intervals, stats = _block_action(rows, block, initial, time, precision, work)
                except CoolingNumericalConvergenceError as exc:
                    details = {**exc.details, "time_index": time_index,
                               "components": unresolved, "precision": precision}
                    reason = str(details.pop("reason"))
                    raise CoolingNumericalConvergenceError(reason, **details) from exc
                except DecimalException as exc:
                    raise CoolingNumericalConvergenceError(
                        "Decimal exponent/invalid arithmetic", time_index=time_index,
                        block=block, precision=precision, used=work.products) from exc
                pending = []
                for target_index in unresolved:
                    lo, hi = intervals[positions[target_index]]
                    lower, upper = _float_nearest(lo), _float_nearest(hi)
                    if math.isfinite(lower) and lower == upper:
                        out[target_index] = lower
                        if audit:
                            ar = _Arithmetic(precision, work)
                            value = Decimal.from_float(lower)
                            bound = max(ar.up.subtract(value, lo), ar.up.subtract(hi, value))
                            records.append({"time_index": time_index, "component": target_index,
                                            "lower": str(lo), "upper": str(hi),
                                            "absolute_error_bound": str(bound), "value_hex": lower.hex(),
                                            **stats})
                    else:
                        pending.append(target_index)
                unresolved = pending
                if not unresolved:
                    break
            if unresolved:
                pending = []
                for target_index in unresolved:
                    resolved = _stable_terminal_rounding(rows, block, initial, time, target_index)
                    if resolved is None:
                        pending.append(target_index)
                        continue
                    value, certificate = resolved
                    out[target_index] = value
                    if audit:
                        records.append({"time_index": time_index, "component": target_index,
                                        "value_hex": value.hex(), "after_precision": PRECISIONS[-1],
                                        "products_used": work.products, **certificate})
                unresolved = pending
            if unresolved:
                raise CoolingNumericalConvergenceError(
                    "binary64 rounding unresolved", time_index=time_index, components=unresolved,
                    precision=PRECISIONS[-1], used=work.products, **{
                        k: v for k, v in stats.items() if k not in ('precision', 'products_used')})
        results.append(out)
        if audit:
            records.append({"time_index": time_index, "kind": "structural_zero_exterior",
                            "indices": sorted(set(range(n))-active), "products_used": work.products})
    return results, records
