"""Registered predicate replay and bounded integration checks.

Developer: Sunghwan Yun
Institution: KAERI

The 36 numerical cases reuse earlier recorded evidence. The minimal integration request
collects their IDs, then executes only affected legacy fixtures and binding
coverage. Full predicate replay remains available through its explicit nodes.
Twelve unreplayed groups and physical-reference gaps are not qualified here.
Set D1SF_ASSERTION_CONTEXT to the pinned test-only context supplied by the caller.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from . import _d1sf_assertion_replay as replay
from . import _d1sf_corrected_assertions as corrected_assertions

CASE_IDS = ('f_omit_actual_control', 'f_omit_zero', 'f_omit_negative', 'f_omit_double', 'B_omit_actual_control', 'B_omit_zero', 'B_omit_negative', 'B_omit_double', 'source_constant_false_flag', 'response_constant_false_flag', 'Ni58_P1_actual_analytic_control', 'Ni58_P1_zero', 'Ni58_P1_negative', 'Ni58_P1_double', 'finite_irradiation_analytic_fixture_control', 'premature_saturation_function', 'handwritten_tail_does_not_consume_cooling', 'T4_scalar_fixture_control', 'T4_same_operands_ignore_wrong_actual_output', 'T4_zero_baseline_branch_ignores_wrong_output', 'unfed_component_small_leakage', 'zero_time_arm_always_zero_solver', 'stable_source_test_literal_zero', 'existing_positive_clip_actual_control', 'no_op_guards_allow_always_zero_metric', 'existing_nonzero_clip_test_rejects_zero', 'CDF_endpoint_interior_reversal', 'CDF_F2_interior_reversal', 'CDF_endpoint_negative_first', 'CDF_F2_negative_first', 'CDF_endpoint_tiny_negative_increment', 'CDF_F2_tiny_negative_increment', 'CDF_valid_prefix_control', 'CDF_monotonic_endpoint_not_full_mapping', 'existing_unified_strict_rejects_[-0.1, 0.5, 1.0]', 'existing_unified_strict_rejects_[0.6, 0.5, 1.0]')


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bound_request() -> tuple[dict, dict]:
    context_path = Path(os.environ["D1SF_ASSERTION_CONTEXT"])
    assert _sha(context_path) == os.environ["D1SF_ASSERTION_CONTEXT_SHA256"]
    context = json.loads(context_path.read_text(encoding="utf-8"))
    project = Path(os.environ["D1SF_TEST_PROJECT_ROOT"]).resolve()
    def checked(row):
        path = (project / row["relative_path"]).resolve()
        assert path.is_relative_to(project)
        assert _sha(path) == row["sha256"]
        return path
    source = checked(context["frozen_request"])
    original = json.loads(source.read_text(encoding="utf-8"))
    snapshots = []
    assert len(original["test_snapshots"]) == len(context["snapshots"])
    for old, bound in zip(original["test_snapshots"], context["snapshots"]):
        path = checked(bound)
        assert old["sha256"] == bound["sha256"]
        assert Path(old["path"]).name == path.name
        snapshots.append({"path": str(path), "sha256": bound["sha256"]})
    request = {"test_snapshots": snapshots,
               "fixed_case_contract": original["fixed_case_contract"]}
    return context, request


def test_registered_predicate_bindings() -> None:
    """The frozen request and the four files the replay runs are the ones bound here.

    The frozen request and its test snapshots are checked against the context
    (the sha256 digest of each file). The two replay modules and the two
    production modules the replay exercises are checked against the sha256
    digests of their release text, listed below. The context records the
    digests these four files had when it was written; all four have been
    edited since, and d1s.py has also changed how it computes the standard
    deviation of a reduction total.
    """
    _, request = _bound_request()
    contract = request["fixed_case_contract"]
    assert tuple(row["case"] for row in contract) == CASE_IDS
    assert len(CASE_IDS) == len(set(CASE_IDS)) == 36
    mutants = [r for r in contract if r["is_observed_nonrejecting_mutant"]]
    controls = [r for r in contract if not r["is_observed_nonrejecting_mutant"]]
    assert len(mutants) == 25 and len(controls) == 11
    assert all(r["expected_fixed_predicate"] == "FAIL" for r in mutants)
    assert sum(r["expected_fixed_predicate"] == "PASS" for r in controls) == 7
    assert sum(r["expected_fixed_predicate"] == "FAIL" for r in controls) == 4
    release = {
        "tests/unit_tests/_d1sf_corrected_assertions.py":
            "8e1c26e26e841faa3f2d33d45151c68444fb9c9db1c6d3d77d00daa070fd09c4",
        "tests/unit_tests/_d1sf_assertion_replay.py":
            "e18339eaa5e385f720589a8b3a1624525363a604b78a0ded57cb70fcc12cfb69",
        "openmc/deplete/d1s_method_f_audit.py":
            "6e8df6926fa456ef96ed6e7a2c3f353c8007d6862d441fee7764d3ec01475d1a",
        "openmc/deplete/d1s.py":
            "2cd3318df0529deac3c56639c4ae4549a47bbad4a15e31c2251ecefbb300a1bc",
    }
    assert _sha(Path(corrected_assertions.__file__)) == release["tests/unit_tests/_d1sf_corrected_assertions.py"]
    assert _sha(Path(replay.__file__)) == release["tests/unit_tests/_d1sf_assertion_replay.py"]
    from openmc.deplete import d1s, d1s_method_f_audit as audit
    package = Path(os.environ["D1SF_TEST_PACKAGE_ROOT"]).resolve()
    for module, relative in [(audit, "openmc/deplete/d1s_method_f_audit.py"),
                             (d1s, "openmc/deplete/d1s.py")]:
        path = Path(module.__file__).resolve()
        assert path == package / relative
        assert _sha(path) == release[relative]


@pytest.fixture(scope="module")
def observed_predicates():
    _, request = _bound_request()
    import numpy as np
    from openmc.deplete import d1s, d1s_method_f_audit as audit
    rows = replay.exercise(request, np, pytest, audit, d1s)
    assert tuple(row["case"] for row in rows) == CASE_IDS
    return {row["case"]: row for row in rows}


@pytest.mark.parametrize("case_id", CASE_IDS, ids=CASE_IDS)
def test_corrected_assertion_case(case_id, observed_predicates):
    row = observed_predicates[case_id]
    assert row["fixed_meta_result"] == "PASS"
    assert row["actual_producer_defect_claim"] is False
