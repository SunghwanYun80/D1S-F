"""D1S-F Method F scaffold verification.

Developer: Sunghwan Yun
Institution: KAERI

This unit test verifies the scaffold integrity after the 14-patch scaffold
sequence is applied to the working copy. The scaffold lays the structural
foundation for Method F (CMake option, #ifdef guards, particle metadata
fields, FilterType enum extension, C++ filter class with empty bodies,
Python wrapper class with NotImplementedError stubs, top-level d1s.py
stubs). NO operative Method F runtime behavior is exercised here — only
that the scaffold is present and inert (raises NotImplementedError in the
right places).

Scaffold acceptance criteria:
    (a) Python ``openmc.filter.FissionParentFilter`` is importable
    (b) Python ``openmc.lib.filter.FissionParentFilter`` is importable
    (c) ``openmc.deplete.d1s.get_fission_parents`` etc. exist as callables
    (d) Method F scaffold stubs raise NotImplementedError when invoked
    (e) ``openmc.deplete.d1s_method_f_yields`` / ``_precompute`` /
        ``_audit`` modules import cleanly
    (f) The "F-side scaffold" pragma marker appears in d1s.py
        at all 3 stub locations (grep traceability)
These checks are PURE Python (no C++ binary required) — pass on D1SF-OFF
build, MD-only build, and Method-F build alike. They certify that the
scaffold is present in source form regardless of which CMake variant
is currently in build_*/ directories.

한국어
------
D1S-F 방식 F의 스캐폴드 무결성 시험. 14-패치 시퀀스 적용 후
구조적 토대 (CMake 옵션, ifdef 가드, 입자 메타데이터 필드, FilterType
enum 확장, 빈 메서드 본문의 C++ 필터 클래스, NotImplementedError 스텁의
Python 래퍼) 가 올바로 자리 잡았는지 검증한다. 방식 F 의 실제 런타임
거동은 검증하지 않는다 — 스캐폴드의 부재가 아니라 비활성성 (inert) 만
확인.
"""
# pragma: F-side scaffold

from __future__ import annotations

import importlib
from pathlib import Path

import pytest


# -----------------------------------------------------------------------------
# (a) + (b) — class importability
# -----------------------------------------------------------------------------


def test_fission_parent_filter_python_class_importable() -> None:
    """openmc.filter.FissionParentFilter must be importable in any build."""
    filter_module = importlib.import_module("openmc.filter")
    assert hasattr(filter_module, "FissionParentFilter"), (
        "FissionParentFilter not found in openmc.filter — scaffold patch "
        "missing or reverted."
    )


def test_fission_parent_filter_lib_class_importable() -> None:
    """openmc.lib.filter.FissionParentFilter (ctypes shim) importable."""
    lib_filter_module = importlib.import_module("openmc.lib.filter")
    assert hasattr(lib_filter_module, "FissionParentFilter"), (
        "FissionParentFilter not found in openmc.lib.filter — scaffold patch "
        "missing or reverted."
    )


def test_fission_parent_filter_lib_registered_in_type_map() -> None:
    """The 'fissionparent' tag is registered in _FILTER_TYPE_MAP."""
    lib_filter_module = importlib.import_module("openmc.lib.filter")
    type_map = getattr(lib_filter_module, "_FILTER_TYPE_MAP", None)
    assert type_map is not None, "openmc.lib.filter._FILTER_TYPE_MAP missing"
    assert "fissionparent" in type_map, (
        "'fissionparent' tag not in _FILTER_TYPE_MAP — scaffold patch "
        "registration missing or reverted."
    )


def test_fissionparent_tag_listed_in_openmc_filter_types() -> None:
    """'fissionparent' must appear in openmc.filter._FILTER_TYPES tuple."""
    filter_module = importlib.import_module("openmc.filter")
    types = getattr(filter_module, "_FILTER_TYPES")
    assert "fissionparent" in types, (
        "'fissionparent' tag not in openmc.filter._FILTER_TYPES — scaffold patch "
        "(tag-tuple addition) missing or reverted."
    )


# -----------------------------------------------------------------------------
# (c) — top-level d1s.py wrappers exist as callables
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "func_name",
    [
        "get_fission_parents",
        "prepare_fission_tallies",
        "apply_fission_yield_correction",
    ],
)
def test_d1s_method_f_top_level_wrapper_exists(func_name: str) -> None:
    """Each scaffold stub must exist as a callable at openmc.deplete.d1s."""
    d1s = importlib.import_module("openmc.deplete.d1s")
    assert hasattr(d1s, func_name), (
        f"openmc.deplete.d1s.{func_name} missing — scaffold patch "
        "missing or reverted."
    )
    assert callable(getattr(d1s, func_name)), (
        f"openmc.deplete.d1s.{func_name} is not callable"
    )


# -----------------------------------------------------------------------------
# (d) — stubs raise NotImplementedError (inert scaffold behavior)
# -----------------------------------------------------------------------------


def test_get_fission_parents_is_callable() -> None:
    """After the yield module landed, ``get_fission_parents`` is implemented and
    delegates to ``d1s_method_f_yields.get_fissionable_nuclides``.

    The previous scaffold assertion ("raises NotImplementedError")
    is intentionally retired here as part of the yield-module transition
    (REPLACE stub with implementation). The function must
    still exist as a callable; semantic correctness is exercised in
    :mod:`test_method_f_yields`.
    """
    d1s = importlib.import_module("openmc.deplete.d1s")
    assert callable(d1s.get_fission_parents)


def test_prepare_fission_tallies_is_callable() -> None:
    """After the precompute landed, ``prepare_fission_tallies`` is implemented
    (no longer a NotImplementedError stub).

    The previous scaffold assertion ("raises NotImplementedError")
    is intentionally retired as part of the precompute transition
    (REPLACE stub with delegating wrapper to
    ``d1s_method_f_precompute.prepare_fission_tallies``). Semantic
    behavior is exercised in :mod:`test_method_f_inventory_precompute`.

    Invoking with a degenerate input (no model and no parents) must
    raise ``ValueError`` — the precompute validation path — NOT the scaffold
    NotImplementedError.

    한국어: 사전계산 이후 wrapper 가 호출 가능 — 스캐폴드의 NotImplementedError 표식은
    의도적으로 회수 (수율 모듈 / 필터 전환 패턴과 동일).
    """
    d1s = importlib.import_module("openmc.deplete.d1s")
    assert callable(d1s.prepare_fission_tallies)
    with pytest.raises(ValueError):
        d1s.prepare_fission_tallies(
            model=None, t_irr=1.0, cooling_times=[0.0],
        )


def test_apply_fission_yield_correction_is_callable() -> None:
    """After the fission-parent filter landed, ``apply_fission_yield_correction`` is implemented
    (no longer a NotImplementedError stub).

    The previous scaffold assertion ("raises NotImplementedError")
    is intentionally retired as part of the filter transition
    (REPLACE stub with implementation). Semantic behavior
    is exercised in :mod:`test_method_f_fission_parent_filter`.

    한국어: 필터 구현 이후 wrapper 가 호출 가능 — 스캐폴드의 NotImplementedError 표식
    은 의도적으로 회수 (수율 모듈 ``load_fission_yields`` 전환 패턴 동일).
    """
    d1s = importlib.import_module("openmc.deplete.d1s")
    assert callable(d1s.apply_fission_yield_correction)
    # Invoking with a degenerate input (no filter) must raise ValueError
    # — the correction validation path — NOT the scaffold NotImplementedError.
    class _FakeTally:
        filters = []
    with pytest.raises(ValueError, match="FissionParentFilter"):
        d1s.apply_fission_yield_correction(_FakeTally(), {}, 0)


def test_load_fission_yields_is_callable() -> None:
    """After the yield module landed, ``load_fission_yields`` is implemented (no
    longer a NotImplementedError stub).

    The previous scaffold assertion ("raises NotImplementedError")
    is intentionally retired as part of the yield-module transition
    (REPLACE stub with implementation). Semantic behavior
    is exercised in :mod:`test_method_f_yields`.
    """
    yields_mod = importlib.import_module(
        "openmc.deplete.d1s_method_f_yields"
    )
    assert callable(yields_mod.load_fission_yields)
    assert callable(yields_mod.interp_yields_linear_log)
    assert callable(yields_mod.get_fissionable_nuclides)


def test_precompute_prepare_fission_tallies_is_callable() -> None:
    """After the precompute landed, the precompute module's
    ``prepare_fission_tallies`` is implemented (no longer a
    NotImplementedError stub).

    Mirrors the d1s.py wrapper transition. Semantic behavior covered
    by :mod:`test_method_f_inventory_precompute`.
    """
    prec_mod = importlib.import_module(
        "openmc.deplete.d1s_method_f_precompute"
    )
    assert callable(prec_mod.prepare_fission_tallies)
    with pytest.raises(ValueError):
        prec_mod.prepare_fission_tallies(
            model=None, t_irr=1.0, cooling_times=[0.0],
        )


def test_audit_write_method_f_audit_log_implemented() -> None:
    """Audit-module writer is implemented.

    ``write_method_f_audit_log`` is no longer a NotImplementedError stub.
    It now requires a ``precompute_table`` + ``output_path`` and refuses
    (with ``AttributeError``) an object lacking the precompute
    ``diagnostics`` / ``provenance`` contract. Mirrors the other
    scaffold-stub -> implementation transitions. Semantic behavior covered
    by :mod:`test_method_f_diagnostics`.
    """
    audit_mod = importlib.import_module("openmc.deplete.d1s_method_f_audit")
    assert callable(audit_mod.write_method_f_audit_log)
    # No longer NotImplementedError; calling with a bad table fails fast
    # with AttributeError (incomplete-log refusal), not NotImplementedError.
    with pytest.raises(AttributeError):
        audit_mod.write_method_f_audit_log(object(), "unused_path.json")


def test_audit_detect_branch_correction_case_implemented() -> None:
    """Branch-correction Case detector is implemented.

    ``detect_branch_correction_case`` is no longer a NotImplementedError
    stub. It is the BRANCH-CORRECTION AUDIT SCAFFOLD: for the default model (here
    ``None``) it returns the label ``'analog'``; the label applies no factor
    (the banking applies C = sigma_f/sigma_t, derived in the collision-sampler conditioning
    audit). Mirrors the other scaffold-stub → implementation transitions.
    Semantic behavior covered by
    :mod:`test_method_f_branch_correction`.
    """
    audit_mod = importlib.import_module("openmc.deplete.d1s_method_f_audit")
    assert callable(audit_mod.detect_branch_correction_case)
    assert audit_mod.detect_branch_correction_case(model=None) == "analog"


# -----------------------------------------------------------------------------
# (e) — modules import cleanly (no import-time errors)
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_name",
    [
        "openmc.deplete.d1s_method_f_yields",
        "openmc.deplete.d1s_method_f_precompute",
        "openmc.deplete.d1s_method_f_audit",
    ],
)
def test_method_f_module_imports_cleanly(module_name: str) -> None:
    """Each new module must import without raising."""
    mod = importlib.import_module(module_name)
    # Each module declares __all__ — verify it is non-empty
    assert hasattr(mod, "__all__"), f"{module_name}.__all__ missing"
    assert len(mod.__all__) > 0, f"{module_name}.__all__ is empty"


# -----------------------------------------------------------------------------
# (f) — pragma marker traceability (grep-friendly)
# -----------------------------------------------------------------------------


def test_pragma_marker_present_in_d1s_py() -> None:
    """Grep traceability: F-side pragma markers appear in d1s.py for each
    top-level Method F entry point declared by the scaffold.

    Originally every entry carried the same ``# pragma:
    F-side scaffold`` marker. As later modules implement
    the entries the marker transitions to ``# pragma: F-side module
    (<module>)`` — see the yield-module transition
    test :func:`test_pragma_marker_present_in_d1s_get_fission_parents`
    and the filter transition test
    :func:`test_apply_fission_yield_correction_is_callable`.

    The aggregate count of *all* F-side pragma markers (scaffold + module)
    must remain >= 3 (the scaffold entry-point count: ``get_fission_parents``,
    ``prepare_fission_tallies``, ``apply_fission_yield_correction``, plus
    a block-header usage of the scaffold string).
    """
    d1s_path = (
        Path(__file__).resolve().parent.parent.parent
        / "openmc" / "deplete" / "d1s.py"
    )
    assert d1s_path.exists(), f"Cannot find d1s.py at {d1s_path}"
    text = d1s_path.read_text(encoding="utf-8")
    # Count BOTH the original scaffold marker AND the post-transition
    # module marker so the test survives the module transitions without
    # being mechanically re-edited at each module landing.
    pragma_count = (
        text.count("F-side scaffold")
        + text.count("F-side module (")
    )
    assert pragma_count >= 3, (
        f"Expected >= 3 F-side pragma markers in d1s.py "
        f"('F-side scaffold' OR 'F-side module (<module>)'), "
        f"found {pragma_count}. Entry-point traceability "
        f"violated — some Method F top-level entry has "
        f"lost its pragma marker."
    )


# -----------------------------------------------------------------------------
# C++ build SHA expectations — informational only (does NOT execute build)
# -----------------------------------------------------------------------------


def test_cmake_method_f_option_present() -> None:
    """CMakeLists.txt L56-63 OPENMC_D1SF_METHOD_F option present."""
    cmake_path = (
        Path(__file__).resolve().parent.parent.parent / "CMakeLists.txt"
    )
    assert cmake_path.exists()
    text = cmake_path.read_text(encoding="utf-8")
    assert "OPENMC_D1SF_METHOD_F" in text, (
        "CMakeLists.txt missing OPENMC_D1SF_METHOD_F option — scaffold "
        "(supposedly no-op) precondition violated; rebuild matrix cannot "
        "exercise the Method F variant."
    )
    assert "add_compile_definitions(OPENMC_D1SF_METHOD_F)" in text, (
        "CMakeLists.txt missing add_compile_definitions for "
        "OPENMC_D1SF_METHOD_F — scaffold precondition violated."
    )
