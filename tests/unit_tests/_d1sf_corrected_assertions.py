"""Scoped assertion repairs; no production imports or fabricated references.

Developer: Sunghwan Yun
Institution: KAERI

These functions consume actual output operands. The case selector binds only the
already observed small fixtures; archive/full-physics claims remain untested.
"""
from decimal import Decimal
from fractions import Fraction
import math


def assert_relative(actual, reference, relative_tolerance):
    """Preserve the named relative criterion, with no absolute-error floor."""
    assert math.isfinite(float(actual)), 'Actual operand must be finite'
    actual = Fraction(float(actual))
    reference = Fraction(reference)
    tolerance = Fraction(relative_tolerance)
    assert tolerance >= 0
    if reference == 0:
        assert actual == 0, 'Exact structural zero required'
    else:
        assert abs(actual-reference) <= tolerance*abs(reference), 'Relative reference comparison failed'


def assert_exact_zero(actual):
    assert math.isfinite(float(actual))
    assert Fraction(float(actual)) == 0, 'Nonzero output contradicts the exact zero target'


def assert_threshold_flag(actual_flag, independent_metric, threshold):
    assert float(actual_flag) in (0.0, 1.0)
    assert float(actual_flag) == float(Fraction(independent_metric) > Fraction(threshold)), 'Wrong threshold branch'


def assert_positive_tail(actual_source, independent_positive_reference, original_upper_bound):
    """Reject a zero output while preserving the original decay-tail bound.

    This assertion does not claim a production relative-accuracy tolerance.
    """
    assert Fraction(independent_positive_reference) > 0
    assert math.isfinite(float(actual_source))
    assert 0 < Fraction(float(actual_source)) < Fraction(original_upper_bound), 'Actual positive tail output required'


def assert_positive_stable_inventory(actual_inventory, independent_yield, elapsed_s):
    """The existing positive small-time fixture excludes an always-zero solver."""
    assert Fraction(independent_yield)*Fraction(elapsed_s) > 0
    assert math.isfinite(float(actual_inventory))
    assert float(actual_inventory) > 0, 'Positive-time fed inventory cannot be identically zero'


def assert_depth1_output(actual_output, independent_baseline, decay_constant):
    """Keep the original baseline-infinity denominator and strict 1e-12 bound."""
    actual = list(actual_output)
    baseline = list(independent_baseline)
    assert len(actual) == len(baseline) and len(baseline) > 0, 'Exact response shape required'
    assert all(math.isfinite(float(x)) for x in actual+baseline)
    base = [Fraction(float(x)) for x in baseline]
    observed = [Fraction(float(x)) for x in actual]
    scale = max(map(abs, base))
    target = [Fraction(float(decay_constant))*x for x in base]
    if scale == 0:
        assert all(x == 0 for x in observed), 'Zero-baseline actual response must be zero'
    else:
        error = max(abs(a-b) for a,b in zip(observed,target))/scale
        assert error < Fraction(1,10**12), 'Actual response fails the original depth-1 normalized-error criterion'


def assert_cdf(cdf, expected_count, independent_prefix=None):
    values = list(cdf)
    assert len(values) == expected_count and expected_count > 0, 'Complete ordered CDF required'
    assert all(math.isfinite(float(x)) for x in values)
    values = [Fraction(float(x)) for x in values]
    assert values[-1] == 1, 'CDF endpoint must be exactly one'
    previous = Fraction(0)
    for current in values:
        assert current >= previous, 'CDF decreases or starts below zero'
        previous = current
    if independent_prefix is not None:
        reference = list(independent_prefix)
        assert len(reference) == expected_count
        for actual,expected in zip(values,reference):
            assert_relative(float(actual),expected,Fraction(1,10**12))


def check_observed_case(name, evidence, contexts):
    """Explicit operand bindings for the 36 reviewed old-witness cases only."""
    first = contexts[0]
    last = contexts[-1]
    if name.startswith(('f_omit_', 'B_omit_')):
        key = 'f_omit' if name.startswith('f_omit_') else 'B_omit'
        assert_relative(first['metrics'][key],Fraction(evidence['exact_reference']),Fraction(1,10**9))
        return 'tiny_positive_relative_no_absolute_floor'
    if name in ('source_constant_false_flag','response_constant_false_flag'):
        key = 'flagged_src' if name.startswith('source_') else 'flagged_resp'
        assert_threshold_flag(first['metrics'][key],Fraction(evidence['independent_metric']),Fraction(evidence['threshold']))
        return 'above_threshold_actual_flag'
    if name.startswith('Ni58_P1_'):
        assert_relative(first['computed_p1'],Decimal(evidence['reference_decimal']),Fraction(1,10**12))
        return 'Ni58_analytic_P1_only_no_archive_claim'
    if name == 'finite_irradiation_analytic_fixture_control':
        assert_relative(float.fromhex(evidence['actual_finite10_hex']),Decimal(evidence['reference_decimal']),Fraction(1,10**6))
        return 'finite_time_actual_operand_vs_Decimal'
    if name == 'premature_saturation_function':
        assert_relative(first['n_hat_sat'][0],Decimal(evidence['independent_finite10_decimal']),Fraction(1,10**6))
        return 'finite_time_actual_operand_vs_Decimal'
    if name == 'handwritten_tail_does_not_consume_cooling':
        assert_positive_tail(evidence['injected_actual_cooling_source'],Decimal(evidence['positive_tail_decimal']),
                             Fraction(1e-10)*Fraction(last['lam_fp'])*Fraction(last['expected_sat']))
        return 'actual_cooling_operand_positive_and_original_bound'
    if name == 'T4_scalar_fixture_control':
        assert_depth1_output(evidence['actual_computed_output'],evidence['synthetic_baseline'],first['lambda_d'])
        return 'actual_response_vs_independent_baseline'
    if name == 'T4_same_operands_ignore_wrong_actual_output':
        assert_depth1_output(evidence['injected_actual_output'],evidence['synthetic_baseline'],first['lambda_d'])
        return 'actual_response_vs_independent_baseline'
    if name == 'T4_zero_baseline_branch_ignores_wrong_output':
        assert_depth1_output(evidence['injected_actual_output'],evidence['old_baseline'],0.0)
        return 'actual_zero_baseline_response'
    if name == 'unfed_component_small_leakage':
        assert_exact_zero(first['n_hat'][2])
        return 'unfed_actual_component_exact_zero'
    if name == 'zero_time_arm_always_zero_solver':
        source=evidence['independent_stable_input']
        assert_positive_stable_inventory(first['n_hat'][0],source['Y'],source['time_s'])
        return 'positive_time_fed_actual_inventory'
    if name == 'stable_source_test_literal_zero':
        assert_exact_zero(evidence['injected_actual_stable_emission'])
        return 'actual_stable_emission_exact_zero'
    if name in ('existing_positive_clip_actual_control','no_op_guards_allow_always_zero_metric','existing_nonzero_clip_test_rejects_zero'):
        reference=Fraction(.02)/sum(map(Fraction,[.1,.05,.02,.01]))
        keys=['delta_Y'] if name=='existing_nonzero_clip_test_rejects_zero' else ['delta_Y','delta_a']
        for key in keys:assert_relative(first['metrics'][key],reference,Fraction(1,10**12))
        return 'unequal_vector_actual_clipping_metric'
    if name.startswith(('CDF_endpoint_', 'CDF_F2_', 'existing_unified_strict_rejects_')):
        assert_cdf(first['cdf'],3)
        return 'complete_CDF_nondecreasing_from_zero'
    if name in ('CDF_valid_prefix_control','CDF_monotonic_endpoint_not_full_mapping'):
        assert_cdf(first['cdf'],3,[Fraction(1,4),Fraction(3,4),Fraction(1)])
        return 'complete_CDF_independent_weight_mapping'
    raise ValueError('Unbound fixed assertion case: '+name)
