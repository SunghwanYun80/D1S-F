"""Focused changed arithmetic tests.

Developer: Sunghwan Yun
Institution: KAERI

Full old CDF fixture is separately required and never reselected by the relative
support policy. These unit references do not qualify transport, the native
install-lifetime contract, or a production Cl proof.
"""
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
from openmc.deplete._d1s_numeric import (
    exact_cdf, rn_ratio, select_support, response_omission, ratio_exceeds,
    RELATIVE_SUPPORT_POLICY, ABSOLUTE_SUPPORT_POLICY,
)
from openmc.deplete.d1s_method_f_audit import compute_support_omission_metrics


def rational_prefixes(weights):
    values = [Fraction.from_float(float(w)) for w in weights]
    total = sum(values)
    prefix = Fraction(0)
    result = []
    for value in values:
        prefix += value
        result.append(float(prefix / total))
    return result


@pytest.mark.parametrize('weights', [[1., 2., 3.], [1.] * 30001,
    [float.fromhex('0x1p-1022'), float.fromhex('0x1p-1022')],
    [1., 2.**-50, 2.**-51]])
def test_complete_cdf_fraction_oracle(weights):
    before = np.asarray(weights).tobytes()
    actual = exact_cdf(weights)
    assert [x.hex() for x in actual] == [x.hex() for x in rational_prefixes(weights)]
    assert actual[-1] == 1. and np.all(np.diff([0.]+actual) > 0)
    assert np.asarray(weights).tobytes() == before


def test_rn_ties_and_range_are_not_mass_changes():
    for numerator, denominator in [(2**53+1, 2**53), (2**53+3, 2**53),
                                    (1, 2**1074), (3, 2**1075)]:
        value, status = rn_ratio(numerator, denominator)
        assert status == 'FINITE'
        assert value.hex() == float(Fraction(numerator, denominator)).hex()
    assert rn_ratio(1, 2**1075) == (None, 'POSITIVE_UNDERFLOW')
    assert rn_ratio(2**1024, 1) == (None, 'OVERFLOW')
    with pytest.raises(ValueError, match='UNREPRESENTABLE_POSITIVE_CDF_INCREMENT'):
        exact_cdf([1., 2.**-1074])
    assert exact_cdf([0., 1., 0.], allow_zero=True) == [0., 1., 1.]


@pytest.mark.parametrize('weights', [[1., float('nan')], [1., float('inf')],
                                     [1., -1.], [0., 0.]])
def test_invalid_complete_distribution_refuses(weights):
    with pytest.raises(ValueError):
        exact_cdf(weights, allow_zero=True)


def test_support_extreme_reference_and_explicit_legacy():
    chosen, report = select_support({'a': 1e308, 'b': 1e308})
    assert chosen == ['a', 'b']
    assert report['reference']['range_status'] == 'OVERFLOW'
    assert report['reference']['value'] is None
    with pytest.raises(ValueError, match='Explicit a_min'):
        select_support({'a': 1.}, a_min=1e-15)
    assert select_support({'a': 1e-20}, a_min=0., policy=ABSOLUTE_SUPPORT_POLICY)[0] == ['a']
    for invalid in [float('nan'), float('inf'), -float('inf')]:
        with pytest.raises(ValueError, match='Nonfinite envelope'):
            select_support({'a': 1., 'bad': invalid})


def test_support_exact_boundary_and_power_two_scale():
    # Exact share = 1/4; equality is omitted under strict >.
    assert select_support({'a': 1., 'b': 3.}, relative_cutoff=.25)[0] == ['b']
    assert select_support({'a': 1., 'b': 3.}, relative_cutoff=math.nextafter(.25, 0.))[0] == ['a', 'b']
    original = {'a': 2.**-60, 'b': 1., 'c': 2.**-20}
    for exponent in [-900, 0, 900]:
        values = {k: math.ldexp(v, exponent) for k, v in original.items()}
        chosen, _ = select_support(values)
        total = sum(Fraction.from_float(v) for v in values.values())
        expected = [k for k, v in values.items() if Fraction.from_float(v) / total > Fraction.from_float(1e-15)]
        assert chosen == expected == ['b', 'c']


@pytest.mark.parametrize('scale', [1., 1e-200, 1e200])
def test_response_extreme_product_fraction(scale):
    values = {'a': 1e-20*scale, 'b': scale}
    proxy = {'a': 1e20*scale, 'b': scale}
    got = compute_support_omission_metrics(values, proxy)
    product = {k: Fraction.from_float(values[k])*Fraction.from_float(proxy[k]) for k in values}
    expected = product['a']/sum(product.values())
    assert got['support_record']['selected_keys'] == ['b']
    assert got['response_fraction']['value'].hex() == float(expected).hex()
    assert got['flagged_resp'] is True
    assert got['response_record']['absolute_omitted']['range_status'] == (
        'POSITIVE_UNDERFLOW' if scale == 1e-200 else 'OVERFLOW' if scale == 1e200 else 'FINITE')


def test_response_unknown_zero_signed_and_exact_threshold():
    assert compute_support_omission_metrics({'a': 1.})['flagged_resp'] is None
    assert compute_support_omission_metrics({'a': 1.}, {'a': 0.})['response_status'] == 'ZERO_RESPONSE_UNEVALUATED'
    assert compute_support_omission_metrics({'a': -1., 'b': 1.}, {'a': 1., 'b': 1.})['flagged_resp'] is None
    with pytest.raises(ValueError, match='missing'):
        compute_support_omission_metrics({'a': 1.}, {})
    assert ratio_exceeds(1, 4, .25) is False
    assert ratio_exceeds(1, 4, math.nextafter(.25, 0.)) is True


def test_same_old_28422_witness_without_support_selection():
    # A missing complete witness is a failure, never an automatic skip/PASS.
    path = os.environ.get('D1SF_OLD_CDF_WITNESS')
    assert path, 'the caller must bind the immutable full old28422 witness and its SHA'
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == os.environ['D1SF_OLD_CDF_WITNESS_SHA256']
    fixture = json.loads(raw)
    assert fixture['root'] == ['U235', 18, 0]
    weights = [float.fromhex(v) for v in fixture['weights_hex']]
    assert len(weights) == len(fixture['keys']) == 28422
    assert len({tuple(k) for k in fixture['keys']}) == 28422
    assert all(math.isfinite(w) and w > 0 for w in weights)
    before = np.asarray(weights).tobytes()
    old_total = sum(weights)
    old = np.cumsum([w/old_total for w in weights])
    old[-1] = 1.
    assert np.any(old > 1.) or np.any(np.diff(np.r_[0., old]) <= 0.)
    current = exact_cdf(weights)  # Deliberately no select_support call.
    assert [v.hex() for v in current] == [v.hex() for v in rational_prefixes(weights)]
    assert np.all(np.diff([0.]+current) > 0.) and current[-1] == 1.
    assert np.asarray(weights).tobytes() == before
