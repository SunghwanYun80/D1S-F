"""Old-assertion sensitivity replay; run only with a caller-supplied context, no transport/CRAM.

Developer: Sunghwan Yun
Institution: KAERI

Original assertion ASTs remain byte-bound to copied test files. Deliberate
result substitutions demonstrate test blindness, not actual producer defects.
Fraction/Decimal references implement separately stated propositions. Scientific
qualification and missing full-case references remain independent obligations.
"""
from __future__ import annotations

import ast
import copy
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback
from . import _d1sf_corrected_assertions as corrected_assertions


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()


def require_pin(row):
    path = Path(row['path'])
    if not path.is_file() or sha(path) != row['sha256']:
        raise ValueError('PIN_MISMATCH: ' + str(path))
    return path


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def observed_assertion(function):
    try:
        function()
    except AssertionError as exc:
        return {'result': 'FAIL', 'exception': 'AssertionError', 'message': str(exc)}
    return {'result': 'PASS'}


def criterion_assert(passed, label):
    assert bool(passed), label


def rational_close(actual, reference, tolerance):
    reference = Fraction(reference)
    if reference == 0:
        return Fraction(actual) == 0
    return abs(Fraction(actual) - reference) <= Fraction(tolerance) * abs(reference)


class Replay:
    def __init__(self, request, numpy, pytest):
        self.np, self.pytest = numpy, pytest
        self.tests = {}
        for row in request['test_snapshots']:
            path = require_pin(row)
            source = path.read_text(encoding='utf-8')
            tree = ast.parse(source, filename=str(path))
            constants = {}
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    try:
                        value = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        continue
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            constants[target.id] = value
            nodes = {n.lineno: n for n in ast.walk(tree) if isinstance(n, ast.Assert)}
            self.tests[path.name] = (path, source, nodes, constants)
        self.rows = []
        self.contexts = []
        self.fixed_contract = {row["case"]: row for row in request["fixed_case_contract"]}

    def old(self, filename, line, values):
        self.contexts.append(dict(values))
        path, source, nodes, constants = self.tests[filename]
        node = nodes[line]
        scope = {'np': self.np, 'pytest': self.pytest, **constants, **values}
        module = ast.Module(body=[copy.deepcopy(node)], type_ignores=[])
        code = compile(ast.fix_missing_locations(module), str(path), 'exec')
        result = observed_assertion(lambda: exec(code, scope))
        return {**result, 'test': filename, 'line': line,
                'assertion': ast.get_source_segment(source, node),
                'test_expression_sha256': hashlib.sha256(
                    ast.dump(node.test, include_attributes=False).encode()).hexdigest()}

    def add(self, name, kind, checks, independent_pass, evidence, expected_old=True,
            expected_oracle=False):
        old_pass = all(row['result'] == 'PASS' for row in checks)
        independent = observed_assertion(
            lambda: criterion_assert(independent_pass, name + ': independent proposition'))
        if old_pass != expected_old or (independent['result'] == 'PASS') != expected_oracle:
            raise AssertionError('UNEXPECTED_REPLAY_OUTCOME: ' + name)
        contract = self.fixed_contract[name]
        if contract['kind'] != kind:
            raise ValueError('FIXED_CASE_KIND_CHANGED: ' + name)
        fixed = observed_assertion(lambda: corrected_assertions.check_observed_case(name, evidence, self.contexts))
        self.contexts = []
        if fixed['result'] != contract['expected_fixed_predicate']:
            raise AssertionError('FIXED_ASSERTION_EXPECTATION_MISMATCH: ' + name)
        self.rows.append({'case': name, 'kind': kind, 'fixed_assertion': fixed,
                          'is_observed_nonrejecting_mutant': contract['is_observed_nonrejecting_mutant'],
                          'fixed_meta_result': 'PASS', 'old_assertions': checks,
                          'independent_assertion': independent, 'evidence': evidence,
                          'interpretation': ('OBSERVED_NONREJECTION_OF_PLANTED_DEFECT'
                              if old_pass and not independent_pass else
                              'RETAINED_CONTROL_OBSERVED'),
                          'actual_producer_defect_claim': False})


def exercise(request, np, pytest, audit, d1s):
    replay = Replay(request, np, pytest)
    F = Fraction
    helper = 'test_method_f_helpers.py'
    pre = 'test_method_f_precompute.py'
    # Independent metric reference: exact supplied binary64 numbers, not audit result.
    coefficients = {(551370, 0): 1., (531350, 1): .1, (561400, 2): 1e-16}
    weights = {(551370, 0): 1.5, (531350, 1): 1.8, (561400, 2): 2.}
    f_ref = F(1e-16) / sum(map(F, coefficients.values()))
    b_ref = F(1e-16) * F(2.)
    actual = audit.compute_support_omission_metrics(coefficients, weights, a_min=1e-15, support_policy="absolute_legacy_v1")
    for key, line, reference in [('f_omit', 167, f_ref), ('B_omit', 187, b_ref)]:
        context = {'expected_f_omit': 1e-16 / (1. + .1 + 1e-16)}
        replay.add(key + '_actual_control', 'REAL_AUDIT_CONTROL',
                   [replay.old(helper, line, {**context, 'metrics': actual})],
                   rational_close(actual[key], reference, F(1, 10**9)),
                   {'actual_hex': actual[key].hex(), 'exact_reference': str(reference)},
                   expected_oracle=True)
        for label, value in [('zero', 0.), ('negative', -float(reference)),
                             ('double', 2 * float(reference))]:
            replaced = dict(actual, **{key: value})
            replay.add(key + '_' + label, 'RESULT_SUBSTITUTION',
                       [replay.old(helper, line, {**context, 'metrics': replaced})],
                       rational_close(value, reference, F(1, 10**9)),
                       {'injected_hex': value.hex(), 'exact_reference': str(reference),
                        'relative_tolerance': '1e-9', 'new_absolute_floor': None})
    # False flag arms cannot establish behavior above their thresholds.
    for label, line, key, true_metric, threshold in [
            ('source', 171, 'flagged_src', F(1, 50), F(.01)),
            ('response', 188, 'flagged_resp', F(.002), F(.001))]:
        replay.add(label + '_constant_false_flag', 'EXTENSION_OF_UNCOVERED_BRANCH',
                   [replay.old(helper, line, {'metrics': {key: 0.}})],
                   0. == float(true_metric > threshold),
                   {'independent_metric': str(true_metric), 'threshold': str(threshold),
                    'note': 'A constant-false function agrees with old below-threshold fixture but fails this independent above-threshold input; no physical percent claim.'})

    # Analytic proposition is specified in the original test; CSV identity is absent.
    with localcontext() as ctx:
        ctx.prec = 160
        lam = Decimal.from_float(2.115e-5)  # [s^-1], original NI58_LAMBDA_1
        t = Decimal(30 * 86400)  # [s], original last test time
        p1 = lam * (-lam*t).exp()
        assert 0 < p1 < Decimal('1e-25')
        actual_p1 = float(d1s._bateman_p_n_closed_form(
            [2.115e-5, 1.132e-7], np.array([30.*86400.]))[0, 0])
        replay.add('Ni58_P1_actual_analytic_control', 'REAL_ANALYTIC_HELPER_CONTROL',
                   [replay.old('test_deplete_d1s_method_d.py', 491,
                               {'computed_p1': actual_p1, 't_label': '30d',
                                'ref': {'P1': float(p1)}})],
                   rational_close(actual_p1, p1, F(1, 10**12)),
                   {'reference_decimal': str(p1), 'actual_hex': actual_p1.hex(),
                    'archive_claim': 'NEEDS_SOURCE; analytic helper scope only'},
                   expected_oracle=True)
        for label, value in [('zero', 0.), ('negative', -float(p1)),
                             ('double', 2*float(p1))]:
            replay.add('Ni58_P1_' + label, 'ANALYTIC_PROPOSITION_NOT_ARCHIVE',
                       [replay.old('test_deplete_d1s_method_d.py', 491,
                                   {'computed_p1': value, 't_label': '30d',
                                    'ref': {'P1': float(p1)}})],
                       rational_close(value, p1, F(1, 10**12)),
                       {'reference_decimal': str(p1), 'injected_hex': value.hex(),
                        'equation': 'P1=lambda1*exp(-lambda1*t)',
                        'archive_claim': 'NEEDS_SOURCE; no archived row manufactured'})
        # One wrong function returns the limit for every time. At50 mean-lives
        # its binary64 output is not itself inaccurate; the independent t10 arm
        # is what rejects this premature-saturation behavior.
        finite10 = Decimal(20) * (1 - Decimal(-10).exp())
        replay.add('finite_irradiation_analytic_fixture_control', 'INDEPENDENT_FORMULA_CONTROL',
                   [replay.old(pre, 203, {'n_hat_sat': np.array([20., 0.]),
                                         'expected_sat': 20.})],
                   rational_close(-20.*math.expm1(-10.), finite10, F(1, 10**6)),
                   {'finite_formula': '-20*math.expm1(-10)',
                     'actual_finite10_hex': (-20.*math.expm1(-10.)).hex(),
                    'reference_decimal': str(finite10),
                    'actual_CRAM_producer': 'NOT_RUN'}, expected_oracle=True)
        replay.add('premature_saturation_function', 'ANALYTIC_BEHAVIOR_COUNTEREXAMPLE',
                   [replay.old(pre, 203, {'n_hat_sat': np.array([20., 0.]),
                                         'expected_sat': 20.})],
                   rational_close(20., finite10, F(1, 10**6)),
                   {'old_lambda_t': 50, 'independent_lambda_t': 10,
                    'injected_function': 'N(t)=Y/lambda for all t>0',
                    'independent_finite10_decimal': str(finite10),
                    'roundoff_limit': 'No claim that rounded20 at50 is a wrong value.'})
        tail = .002 * 20. * float(Decimal(-30).exp())
        expected_tail = Decimal.from_float(.002) * Decimal(20) * Decimal(-30).exp()
        replay.add('handwritten_tail_does_not_consume_cooling', 'UNCONSUMED_OUTPUT_COUNTEREXAMPLE',
                   [replay.old(pre, 212, {'r_fp_tail': tail, 'lam_fp': .002,
                                         'expected_sat': 20.})],
                   F(0) == F(expected_tail),
                   {'injected_actual_cooling_source': 0., 'positive_tail_decimal': str(expected_tail),
                    'note': 'Old test recomputes math.exp and never reads the injected producer output. No production cooling call or accuracy qualification.'})

    # Depth-1 case: synthetic baseline tests the proposition's wiring, not baseline data.
    lam = 1.132e-7
    base = np.array([1., 2.])
    factor = d1s._method_d_depth1_reduction_factor(lam, t_cool=0.)
    computed, expected = factor*base, lam*base
    rel_diff = float(np.max(np.abs(computed-expected))) / float(np.max(np.abs(base)))
    mutant = 2*lam*base
    exact_diff = max(abs(F(float(v))-F(lam)*F(float(b))) for v, b in zip(mutant, base))
    valid_diff = max(abs(F(float(v))-F(lam)*F(float(b))) for v, b in zip(computed, base))
    replay.add('T4_scalar_fixture_control', 'REAL_SCALAR_HELPER_SYNTHETIC_BASELINE',
               [replay.old('test_method_d_depth1_reduction.py', 174,
                           {'factor': factor, 'lambda_d': lam}),
                replay.old('test_method_d_depth1_reduction.py', 191,
                           {'rel_diff': rel_diff})],
               valid_diff/F(2) < F(1, 10**12),
               {'actual_archived_baseline_12_cells': 'NEEDS_SOURCE',
                'actual_computed_output': computed.tolist(),
                'synthetic_baseline': base.tolist(),
                'independent_error': str(valid_diff/F(2))}, expected_oracle=True)
    replay.add('T4_same_operands_ignore_wrong_actual_output', 'PROPOSITION_WIRING_ONLY',
               [replay.old('test_method_d_depth1_reduction.py', 174,
                           {'factor': factor, 'lambda_d': lam}),
                replay.old('test_method_d_depth1_reduction.py', 191,
                           {'rel_diff': rel_diff, 'response_label': 'synthetic',
                            't_cool_label': 'synthetic'})],
               exact_diff / F(2) < F(1, 10**12),
               {'synthetic_baseline': base.tolist(), 'injected_actual_output': mutant.tolist(),
                'old_rel_diff': rel_diff, 'independent_normalized_error': str(exact_diff/F(2)),
                'actual_archived_baseline_12_cells': 'NEEDS_SOURCE; no baseline fabricated'})
    replay.add('T4_zero_baseline_branch_ignores_wrong_output', 'PROPOSITION_WIRING_ONLY',
               [replay.old('test_method_d_depth1_reduction.py', 188,
                           {'abs_diff': np.zeros(2)})],
               F(1, 10**13) == 0,
               {'old_baseline': [0., 0.], 'injected_actual_output': [1e-13, 0.],
                'actual_archived_baseline_claim': 'NEEDS_SOURCE'})
    replay.add('unfed_component_small_leakage', 'RESULT_SUBSTITUTION',
               [replay.old(pre, 135, {'n_hat': np.array([1., 1., 1e-13])})],
               F(1e-13) == 0, {'exact_graph_target': 0, 'injected_leakage': 1e-13})
    replay.add('zero_time_arm_always_zero_solver', 'EXTENSION_OF_UNCOVERED_BRANCH',
               [replay.old(pre, 154, {'n_hat': np.zeros(3)}),
                replay.old(pre, 159, {'r_k': np.zeros(3)})],
               F(0) == F(.1)*F(.001),
               {'independent_stable_input': {'Y': .1, 'time_s': .001},
                'equation': 'N=Y*t', 'injected_function': 'alwayszero'})
    replay.add('stable_source_test_literal_zero', 'UNCONSUMED_OUTPUT_COUNTEREXAMPLE',
               [replay.old(pre, 233, {'n_hat': np.array([100.]), 'yield_stable': .1,
                                     't_eval': 1000.}),
                replay.old(pre, 236, {'n_hat': np.array([100.]), 'lam_k': 0.})],
               F(1e-13) == 0, {'injected_actual_stable_emission': 1e-13,
                              'exact_reference': 0, 'production_source_not_called': True})
    no_op = audit.compute_yield_clipping_metrics([.07, .012, 1e-6, .0031],
                                                [.07, .012, 1e-6, .0031])
    zero_guard = audit.compute_yield_clipping_metrics([0., 0.], [0., 0.])
    exact_clip = F(.02) / sum(map(F, [.1, .05, .02, .01]))
    clipped_actual = audit.compute_yield_clipping_metrics(
        [.1, .05, .02, .01], [.1, .05, 0., .01])
    replay.add('existing_positive_clip_actual_control', 'REAL_AUDIT_CONTROL',
               [replay.old('test_method_f_yield_clipping.py', 73,
                           {'metrics': clipped_actual, 'expected_delta': .02/.18}),
                replay.old('test_method_f_yield_clipping.py', 74,
                           {'metrics': clipped_actual, 'expected_delta': .02/.18})],
               all(rational_close(clipped_actual[k], exact_clip, F(1, 10**12))
                   for k in ['delta_Y', 'delta_a']),
               {'exact_reference': str(exact_clip), 'actual': clipped_actual},
               expected_oracle=True)
    replay.add('no_op_guards_allow_always_zero_metric', 'EXTENSION_OF_UNCOVERED_BRANCH',
               [replay.old(pre, 258, {'metrics': no_op}),
                replay.old(pre, 259, {'metrics': no_op}),
                replay.old(pre, 261, {'metrics': no_op}),
                replay.old('test_method_f_yield_clipping.py', 156, {'metrics': zero_guard}),
                replay.old('test_method_f_yield_clipping.py', 157, {'metrics': zero_guard})],
               rational_close(0., exact_clip, F(1, 10**12)),
               {'independent_unequal_vectors': [[.1, .05, .02, .01], [.1, .05, 0., .01]],
                'reference': str(exact_clip), 'injected_function': 'alwayszero metrics'})
    replay.add('existing_nonzero_clip_test_rejects_zero', 'RETAINED_DISCRIMINATORY_CONTROL',
               [replay.old('test_method_f_yield_clipping.py', 73,
                           {'metrics': {'delta_Y': 0.}, 'expected_delta': .02/.18})],
               rational_close(0., exact_clip, F(1, 10**12)),
               {'existing_control': 'Do not label wholeclipping family untested.'}, expected_old=False)

    # Pure explicit CDF fixtures; never substitutes for28422oldweights.
    def monotone(cdf):
        values = [F(0)] + [F(float(x)) for x in cdf]
        return values[-1] == 1 and all(b >= a for a, b in zip(values, values[1:]))
    cdf_cases = [('interior_reversal', [.6, .5, 1.], False),
                 ('negative_first', [-.1, .5, 1.], True),
                 ('tiny_negative_increment', [.5, np.nextafter(.5, 0.), 1.], True)]
    for name, vector, precompute_accepts in cdf_cases:
        cdf = np.asarray(vector)
        context = {'cdf': cdf, 'key': ('synthetic', 0)}
        replay.add('CDF_endpoint_' + name, 'STRUCTURAL_FIXTURE',
                   [replay.old('test_method_d_helpers.py', 311, context)],
                   monotone(cdf), {'cdf_hex': [float(v).hex() for v in cdf]})
        replay.add('CDF_F2_' + name, 'STRUCTURAL_FIXTURE',
                   [replay.old('test_method_f_f2_precompute.py', 303, context),
                    replay.old('test_method_f_f2_precompute.py', 307, context)],
                   monotone(cdf), {'cdf_hex': [float(v).hex() for v in cdf],
                                   'old_precompute_bound': 'diff(cdf)>=-1e-15; first omitted'},
                   expected_old=precompute_accepts)
    cdf = np.array([.3, .8, 1.])
    exact_prefix = [F(1, 4), F(3, 4), F(1)]  # exact independentweights1,2,1
    valid_cdf = np.array([.25, .75, 1.])
    replay.add('CDF_valid_prefix_control', 'INDEPENDENT_RATIONAL_FIXTURE_CONTROL',
               [replay.old('test_d1sf_unified_kernel.py', 229, {'cdf': valid_cdf}),
                replay.old('test_d1sf_unified_kernel.py', 230, {'cdf': valid_cdf})],
               all(F(float(v)) == r for v, r in zip(valid_cdf, exact_prefix)),
               {'weights': [1, 2, 1], 'cdf': valid_cdf.tolist()}, expected_oracle=True)
    replay.add('CDF_monotonic_endpoint_not_full_mapping', 'STRUCTURAL_MAPPING_FIXTURE',
               [replay.old('test_d1sf_unified_kernel.py', 229, {'cdf': cdf}),
                replay.old('test_d1sf_unified_kernel.py', 230, {'cdf': cdf})],
               all(rational_close(float(v), r, F(1, 10**12)) for v, r in zip(cdf, exact_prefix)),
               {'independent_weights': [1, 2, 1], 'expected_prefix': list(map(str, exact_prefix)),
                'injected_cdf': cdf.tolist(), 'scope': 'Not28422case'})
    for vector in [[-.1, .5, 1.], [.6, .5, 1.]]:
        cdf = np.array(vector)
        replay.add('existing_unified_strict_rejects_' + str(vector),
                   'RETAINED_DISCRIMINATORY_CONTROL',
                   [replay.old('test_d1sf_unified_kernel.py', 229, {'cdf': cdf})],
                   monotone(cdf), {'cdf': vector}, expected_old=False)
    return replay.rows

