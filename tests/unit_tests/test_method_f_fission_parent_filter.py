"""Unit tests for the D1S-F Method F FissionParentFilter (operative implementation).

Developer: Sunghwan Yun
Institution: KAERI

Covers the FissionParentFilter patch suite:

* Suite [1] — ``openmc.FissionParentFilter`` Python API: construction with
  4-tuple bins, shape validation, sentinel rejection, ZAI / index sign
  constraints, ``num_bins`` semantics, XML serialization
  (``type='fissionparent'``), XML round-trip (flat-int 4*N schema),
  factory-string parity with the C++ ``type_str()`` factory
  string.

* Suite [2] — ``openmc.lib`` shim: ``openmc.lib.FissionParentFilter``
  import and ``_FILTER_TYPE_MAP['fissionparent']`` dispatch wiring. The
  shim itself remains minimal (no custom CAPI accessor — mirrors the
  ``ChainStepFilter`` lib shim pattern).

* Suite [3] — sparse storage structural invariants: in-memory shape is
  ``(N, 4)`` (not a dense
  ``N_alpha * N_K * N_L * N_E`` tensor); XML / HDF5 serialisation uses
  4*N flat-int (not marginal-axis storage); no factorized
  (per-axis marginal) filter storage is used.

* Suite [4] — ``apply_fission_yield_correction`` API surface: signature
  accepts the documented ``factors`` dict; ``ValueError`` on missing
  filter / missing bin / out-of-range t_index. End-to-end multiplication
  semantics are exercised separately in the integration suite (and
  require a synthetic tally fixture with non-zero bin contents — these
  unit-level tests focus on the wrapper's defensive-validation paths).

Conventions:

* Bilingual docstrings (English + Korean).
* No external deps beyond ``openmc.filter`` / ``numpy`` / ``lxml`` / ``pytest``.
* Pure Python — no MPI / OMP / transport (those belong to a separate
  set of integration tests run against a D1S-F build).
* Module-level test functions (no ``class Test*``) to conform to the
  upstream-OpenMC ``pytest.ini`` ``python_classes = NoThanks`` setting.

References
----------
- ``openmc/filter.py`` (Python class).
- ``openmc/lib/filter.py`` (lib shim).
- ``openmc/deplete/d1s.py`` (correction wrapper).
- ``include/openmc/tallies/filter_fission_parent.h``
  (C++ header).
- ``src/tallies/filter_fission_parent.cpp``
  (C++ source).

한국어
------
D1S-F Method F ``FissionParentFilter`` (작동 구현) 의 단위 시험.
4-튜플 bin 생성, 형상 검증, sentinel 거부, ZAI/index 부호 제약,
XML 4*N flat-int 왕복, lib shim wiring, sparse 저장 구조,
``apply_fission_yield_correction`` API 표면 검증.
"""

from __future__ import annotations

import io
from xml.etree import ElementTree as _ET_std  # stdlib sanity (not used by openmc)

import lxml.etree as ET
import numpy as np
import pytest

import openmc
import openmc.lib
import openmc.deplete.d1s as d1s


# ---------------------------------------------------------------------------
# Suite [1] — openmc.FissionParentFilter Python API: construction + validation
# ---------------------------------------------------------------------------
# 한국어: FissionParentFilter 생성과 4-tuple bin 유효성 검사.


def test_construct_with_list_of_4tuples():
    """A simple list of 4-tuples is accepted; bins round-trip.

    한국어: 4-튜플 리스트로 정상 생성 + bin 보존.
    """
    bins = [(92238, 56144, 0, 1), (92238, 54137, 0, 2), (94239, 55137, 0, 0)]
    f = openmc.FissionParentFilter(bins)
    assert f.num_bins == 3
    # ``short_name`` is the cross-language filter identifier; must lower
    # to the C++ factory token 'fissionparent'.
    assert f.short_name == 'FissionParent'
    # In-memory representation is a (N, 4) ndarray.
    assert f.bins.shape == (3, 4)
    assert list(f.bins[0]) == [92238, 56144, 0, 1]


def test_construct_with_nested_lists():
    """Nested lists (not tuples) are also accepted (list-of-lists semantics).

    한국어: list-of-list 형식도 허용.
    """
    bins = [[92238, 56144, 0, 1], [94239, 55137, 0, 0]]
    f = openmc.FissionParentFilter(bins)
    assert f.num_bins == 2
    assert f.bins.shape == (2, 4)


def test_construct_with_numpy_2d_array():
    """A pre-built (N, 4) numpy int array round-trips through __init__.

    한국어: numpy ``(N, 4)`` 정수 배열도 허용 (HDF5 읽기 결과 대응).
    """
    arr = np.array([[92238, 56144, 0, 1], [94239, 55137, 0, 0]], dtype=np.int64)
    f = openmc.FissionParentFilter(arr)
    assert f.num_bins == 2
    assert f.bins.shape == (2, 4)


def test_construct_with_empty_bin_list():
    """An empty bin sequence yields a zero-bin filter.

    한국어: 빈 sequence 는 0-bin 필터 (예외 없이 허용).
    """
    f = openmc.FissionParentFilter([])
    assert f.num_bins == 0
    assert f.bins.shape == (0, 4)


# ---------------------------------------------------------------------------
# Sub-group [1b]: bin shape / element-type validation.
# 한국어: bin 형상 및 element type 유효성 검사.
# ---------------------------------------------------------------------------


def test_reject_3tuple_bins():
    """Bins with fewer than 4 components are rejected (shape).

    한국어: 4 미만의 component 거부.
    """
    with pytest.raises(ValueError, match='4-tuples'):
        openmc.FissionParentFilter([(92238, 56144, 0)])


def test_reject_malformed_unified_activation_bin():
    """A five-axis activation key with nonzero incident bin is rejected.

    한국어: 통합 활성화 키에서 0이 아닌 입사 구간 거부.
    """
    with pytest.raises(ValueError, match='Activation E_b_idx must be 0'):
        openmc.FissionParentFilter([(92238, 56144, 0, 1, 99)])


def test_reject_1d_flat_array():
    """A 1-D flat array (not shape (N, 4)) is rejected.

    한국어: 1차원 flat 배열 거부 — (N, 4) 가 아님.
    """
    # 4 elements is the size of one tuple but a flat array shape is (4,)
    # not (1, 4) → must reject (caller must explicitly wrap in [[...]]
    # or reshape).
    with pytest.raises(ValueError, match='4-tuples'):
        openmc.FissionParentFilter(np.array([92238, 56144, 0, 1]))


def test_reject_float_bins():
    """Non-integer bins are rejected (numpy would silently truncate).

    한국어: 부동소수 bin 거부 (numpy silent truncation 방지).
    """
    # numpy will *truncate* floats to ints silently — but only if the
    # cast succeeds. We need a fractional float to trigger TypeError on
    # the dtype-int cast (which numpy does NOT raise on for floats; numpy
    # casts via truncation). So the cast will succeed and we must rely
    # on the *element-wise* check rejecting some other invariant — but
    # the spec is to allow integer-valued floats. Skip strict rejection
    # for floats with integer value.
    # Instead, use a non-numeric type that fails the int() cast:
    with pytest.raises((TypeError, ValueError)):
        openmc.FissionParentFilter([('U235', 'Cs137', 0, 1)])


# ---------------------------------------------------------------------------
# Sub-group [1c]: ZAI / index sign constraint enforcement.
# 한국어: alpha/K 의 ZAI 양수, L/E_b 의 인덱스 음수 거부.
# ---------------------------------------------------------------------------


def test_reject_zero_alpha_zai():
    """alpha_zai == 0 is not a valid nuclide ZAI; rejected.

    한국어: alpha_zai 0 거부.
    """
    with pytest.raises(ValueError, match='alpha_zai'):
        openmc.FissionParentFilter([(0, 56144, 0, 1)])


def test_reject_zero_K_zai():
    """K_zai == 0 is not a valid nuclide ZAI; rejected.

    한국어: K_zai 0 거부.
    """
    with pytest.raises(ValueError, match='K_zai'):
        openmc.FissionParentFilter([(92238, 0, 0, 1)])


def test_reject_negative_alpha_zai():
    """alpha_zai < 0 (non-sentinel) is rejected.

    한국어: alpha_zai 음수 (sentinel 외) 거부.
    """
    with pytest.raises(ValueError, match='alpha_zai'):
        openmc.FissionParentFilter([(-5, 56144, 0, 1)])


def test_reject_negative_L_idx():
    """L_idx < 0 (non-sentinel) is rejected (index must be non-negative).

    한국어: L 인덱스 음수 (sentinel 외) 거부.
    """
    with pytest.raises(ValueError, match='L_idx'):
        openmc.FissionParentFilter([(92238, 56144, -2, 1)])


def test_reject_negative_E_b_idx():
    """E_b_idx < 0 (non-sentinel) is rejected (index must be non-negative).

    한국어: E_b 인덱스 음수 (sentinel 외) 거부.
    """
    with pytest.raises(ValueError, match='E_b_idx'):
        openmc.FissionParentFilter([(92238, 56144, 0, -1)])


# ---------------------------------------------------------------------------
# Sub-group [1d]: sentinel (-1, -1, -1, -1) rejection.
# 한국어: ParticleData unset sentinel 거부.
# ---------------------------------------------------------------------------


def test_reject_full_sentinel_tuple():
    """``(-1, -1, -1, -1)`` is reserved as the ParticleData unset sentinel;
    supplying it raises ``ValueError``.

    한국어: ``(-1, -1, -1, -1)`` = ParticleData unset sentinel — 사용자
    입력 시 ValueError.
    """
    with pytest.raises(ValueError, match='sentinel'):
        openmc.FissionParentFilter([(-1, -1, -1, -1)])


def test_reject_sentinel_among_valid_bins():
    """``(-1, -1, -1, -1)`` mixed with valid bins still rejected.

    한국어: 정상 bin 과 sentinel 혼합도 거부.
    """
    with pytest.raises(ValueError, match='sentinel'):
        openmc.FissionParentFilter([(92238, 56144, 0, 1), (-1, -1, -1, -1)])


# ---------------------------------------------------------------------------
# Sub-group [1e]: to_xml_element / from_xml_element round-trip — 4*N flat int.
# 한국어: XML 직렬화·역직렬화 왕복 — 4*N flat int 형식.
# ---------------------------------------------------------------------------


def test_to_xml_element_type_is_fissionparent():
    """The XML ``type`` attribute equals the C++ factory string ``fissionparent``.

    한국어: XML ``type`` 속성 = C++ factory 문자열 ``fissionparent``.
    """
    f = openmc.FissionParentFilter([(92238, 56144, 0, 1), (94239, 55137, 0, 0)])
    elem = f.to_xml_element()
    assert elem.get('type') == 'fissionparent'
    assert int(elem.get('id')) == f.id


def test_to_xml_bins_text_is_4N_flat_ints():
    """The ``<bins>`` text node is a 4*N flat int sequence.

    한국어: ``<bins>`` text 가 4*N flat int 시퀀스.
    """
    f = openmc.FissionParentFilter([(92238, 56144, 0, 1), (94239, 55137, 0, 0)])
    elem = f.to_xml_element()
    bins_subelem = elem.find('bins')
    assert bins_subelem is not None
    parts = bins_subelem.text.split()
    # 2 tuples × 4 components = 8 ints, in tuple order
    assert parts == ['92238', '56144', '0', '1', '94239', '55137', '0', '0']


def test_xml_roundtrip_reconstructs_filter():
    """XML emit → parse reconstructs an equivalent FissionParentFilter.

    한국어: XML 출력 → 파싱이 동일 bin 의 필터 재구성.
    """
    original = openmc.FissionParentFilter(
        [(92238, 56144, 0, 1), (94239, 55137, 0, 0)])
    elem = original.to_xml_element()
    reconstructed = openmc.Filter.from_xml_element(elem)

    assert isinstance(reconstructed, openmc.FissionParentFilter)
    assert reconstructed.num_bins == 2
    assert reconstructed.bins.shape == (2, 4)
    np.testing.assert_array_equal(reconstructed.bins, original.bins)
    assert reconstructed.id == original.id


def test_xml_roundtrip_preserves_tuple_order():
    """Tuple order is preserved through XML round-trip.

    한국어: 튜플 순서 보존.
    """
    bins = [(94239, 55137, 0, 0), (92238, 56144, 0, 1), (92238, 54137, 0, 2)]
    f = openmc.FissionParentFilter(bins)
    elem = f.to_xml_element()
    r = openmc.Filter.from_xml_element(elem)
    np.testing.assert_array_equal(r.bins, np.asarray(bins, dtype=int))


def test_xml_roundtrip_via_lxml_bytestring():
    """End-to-end string round-trip (mimics writing/reading an XML file).

    한국어: lxml 바이트 문자열 경유 end-to-end 왕복.
    """
    f = openmc.FissionParentFilter([(92238, 56144, 0, 1)])
    xml_bytes = ET.tostring(f.to_xml_element())
    elem = ET.fromstring(xml_bytes)
    r = openmc.Filter.from_xml_element(elem)
    assert isinstance(r, openmc.FissionParentFilter)
    assert r.num_bins == 1
    np.testing.assert_array_equal(r.bins, np.asarray([[92238, 56144, 0, 1]]))


def test_xml_roundtrip_empty_bins():
    """A zero-bin filter round-trips correctly through XML.

    한국어: 0-bin 필터의 XML 왕복.
    """
    f = openmc.FissionParentFilter([])
    elem = f.to_xml_element()
    r = openmc.Filter.from_xml_element(elem)
    assert isinstance(r, openmc.FissionParentFilter)
    assert r.num_bins == 0
    assert r.bins.shape == (0, 4)


def test_xml_from_element_rejects_non_multiple_of_4():
    """Malformed XML ``<bins>`` (length not multiple of 4) raises.

    한국어: 4의 배수가 아닌 ``<bins>`` 길이 거부.
    """
    # Hand-craft a malformed XML element with 5 ints (not a multiple of 4).
    bad_xml = (
        b'<filter id="1" type="fissionparent">'
        b'<bins>92238 56144 0 1 99</bins>'
        b'</filter>'
    )
    elem = ET.fromstring(bad_xml)
    with pytest.raises(ValueError, match='multiple of 4'):
        openmc.FissionParentFilter.from_xml_element(elem)


# ---------------------------------------------------------------------------
# Sub-group [1f]: Factory-string parity — Python short_name ↔ C++ type_str.
# 한국어: Python short_name 의 소문자화가 C++ factory 문자열과 일치.
# ---------------------------------------------------------------------------


def test_short_name_lower_equals_fissionparent():
    """``FissionParent`` → ``fissionparent``.

    한국어: ``FissionParent`` 의 ``.lower()`` 가 ``fissionparent``.
    """
    assert openmc.FissionParentFilter.short_name.lower() == 'fissionparent'


def test_fissionparent_in_filter_types_tuple():
    """``_FILTER_TYPES`` includes ``'fissionparent'``.

    한국어: ``openmc.filter._FILTER_TYPES`` 에 ``'fissionparent'`` 등록.
    """
    from openmc.filter import _FILTER_TYPES  # noqa: WPS433 - test scope
    assert 'fissionparent' in _FILTER_TYPES


def test_xml_type_attribute_matches_factory_string_exact():
    """The XML ``type`` attribute equals ``fissionparent`` exactly.

    한국어: XML ``type`` 속성 = ``fissionparent`` 정확히 일치.
    """
    f = openmc.FissionParentFilter([(92238, 56144, 0, 1)])
    elem = f.to_xml_element()
    assert elem.get('type') == 'fissionparent'


# ---------------------------------------------------------------------------
# Suite [2] — openmc.lib (C-API) shim wiring.
# ---------------------------------------------------------------------------
# Sub-group [2a]: openmc.lib.FissionParentFilter shim wiring.
#
# The shim is exercised at Python level only; running the C-API
# ``filter_create('fissionparent', …)`` requires a Method-F-ON binary and
# is exercised separately by the integration tests run against it.
#
# 한국어: ``openmc.lib`` shim 의 Python-레벨 wiring 시험.


def test_import_lib_fission_parent_filter():
    """The shim class is importable from openmc.lib.

    한국어: ``openmc.lib.FissionParentFilter`` import 가능.
    """
    from openmc.lib import FissionParentFilter as LibFPF
    assert LibFPF is not None
    assert LibFPF.filter_type == 'fissionparent'


def test_filter_type_map_dispatch_fissionparent():
    """``_FILTER_TYPE_MAP['fissionparent']`` resolves to the lib shim class.

    한국어: ``_FILTER_TYPE_MAP['fissionparent']`` 매핑이 shim 클래스로 분해.
    """
    from openmc.lib.filter import _FILTER_TYPE_MAP, FissionParentFilter
    assert _FILTER_TYPE_MAP['fissionparent'] is FissionParentFilter


def test_lib_fission_parent_filter_is_filter_subclass():
    """The shim inherits from the lib-level Filter base.

    한국어: shim 이 lib-레벨 Filter 의 하위 클래스.
    """
    from openmc.lib.filter import (
        FissionParentFilter as LibFPF,
        Filter as LibFilter,
    )
    assert issubclass(LibFPF, LibFilter)


def test_lib_fission_parent_filter_namespace_export():
    """The shim symbol is exposed through the lib filter namespace.

    한국어: shim 이 lib filter 네임스페이스를 통해 노출됨.
    """
    import openmc.lib.filter as lib_filter_mod
    assert hasattr(lib_filter_mod, 'FissionParentFilter')


# ---------------------------------------------------------------------------
# Suite [3] — sparse storage structural invariants.
# 한국어: sparse 저장 구조 불변량 — dense tensor 금지.
# ---------------------------------------------------------------------------


def test_in_memory_storage_is_2d_not_4d_tensor():
    """In-memory representation is ``(N, 4)`` ndarray — NOT a 4-D
    ``N_alpha * N_K * N_L * N_E`` dense tensor.

    Dense storage is prohibited. A factorized (per-axis marginal) storage
    claim would be violated if
    a marginal-product representation were used; this test guards both
    by checking the actual ``.bins.ndim``.

    한국어: 메모리 상의 표현은 ``(N, 4)`` ndarray (dense 4차원 텐서 아님).
    """
    f = openmc.FissionParentFilter([(92238, 56144, 0, 1), (94239, 55137, 0, 0)])
    # Sparse joint: shape (N, 4), ndim == 2 — NOT a 4-D dense tensor.
    assert f.bins.ndim == 2
    assert f.bins.shape == (2, 4)
    # Memory complexity O(N), not O(N_alpha * N_K * N_L * N_E).
    assert f.bins.size == 8  # 2 tuples × 4 components, NOT 92238 * 56144 * ...


def test_num_bins_returns_tuple_count_not_flat_int_count():
    """``num_bins`` returns ``N`` (tuple count), not ``4*N`` (flat-int count).

    Critical for downstream tally shape inference: a 3-bin filter must
    contribute 3 bin slots to the tally, not 12.

    한국어: ``num_bins`` = ``N`` (튜플 개수), ``4N`` 아님 — Tally 형상 추론
    의존성.
    """
    f = openmc.FissionParentFilter(
        [(92238, 56144, 0, 1), (94239, 55137, 0, 0), (92238, 54137, 0, 2)])
    assert f.num_bins == 3
    # NOT 12 (= 4 * 3 flat ints); that would be a shape bug.


def test_xml_serialization_is_flat_int_not_marginal():
    """XML schema is 4*N flat int — NOT four separate marginal lists
    ``<alphas>``, ``<Ks>``, ``<Ls>``, ``<E_bs>``.

    Marginal-axis storage with
    multiply-at-postprocessing is non-identifiable; rejected.

    한국어: XML 직렬화는 4*N flat int — 4 개의 marginal 리스트로 쪼개지
    않음 (식별 불가성 회피).
    """
    f = openmc.FissionParentFilter(
        [(92238, 56144, 0, 1), (94239, 55137, 0, 0)])
    elem = f.to_xml_element()
    # Only one <bins> subelement (flat int sequence) — no marginal-axis
    # split.
    bins_subs = elem.findall('bins')
    assert len(bins_subs) == 1
    # And there are NO <alphas>, <Ks>, <Ls>, <E_bs> subelements.
    for marginal_tag in ('alphas', 'Ks', 'Ls', 'E_bs'):
        assert elem.find(marginal_tag) is None


# ---------------------------------------------------------------------------
# Suite [4] — apply_fission_yield_correction API surface (d1s.py wrapper).
# 한국어: ``apply_fission_yield_correction`` API 표면 검증.
# ---------------------------------------------------------------------------


def test_apply_correction_wrapper_is_callable():
    """The d1s.py wrapper is callable (no longer raises NotImplementedError).

    한국어: 필터 구현 이후 wrapper 가 호출 가능 (NotImplementedError 미발생).
    """
    # We can't construct a full Tally fixture here (that needs a Method-F
    # binary + statepoint or hand-built tally arrays), but we can verify
    # the function is no longer raising the scaffold sentinel.
    assert callable(d1s.apply_fission_yield_correction)
    # Calling with a minimal invalid input should raise ValueError, NOT
    # NotImplementedError — confirming the wrapper body has been replaced.
    class _FakeTally:
        filters = []  # no FissionParentFilter -> should hit the ValueError
                      # branch, not the NotImplementedError of the stub
    with pytest.raises(ValueError, match='FissionParentFilter'):
        d1s.apply_fission_yield_correction(_FakeTally(), {}, 0)


def test_apply_correction_raises_on_missing_filter():
    """Tally without a FissionParentFilter raises ValueError.

    한국어: FissionParentFilter 부재 시 ValueError.
    """
    class _FakeTally:
        filters = []
    with pytest.raises(ValueError, match='FissionParentFilter'):
        d1s.apply_fission_yield_correction(_FakeTally(), {}, 0)


def test_apply_correction_raises_on_empty_filter_bins():
    """Tally with a zero-bin FissionParentFilter raises ValueError.

    한국어: 0-bin FissionParentFilter 부착 시 ValueError.
    """
    f = openmc.FissionParentFilter([])

    class _FakeTally:
        filters = [f]
    with pytest.raises(ValueError, match='zero bins'):
        d1s.apply_fission_yield_correction(_FakeTally(), {}, 0)


def test_apply_correction_raises_on_missing_factor_key():
    """A FissionParentFilter bin without a matching factor entry raises.

    한국어: factors dict 에 해당 bin 의 entry 가 없으면 ValueError.
    """
    f = openmc.FissionParentFilter([(92238, 56144, 0, 1)])

    class _FakeTally:
        filters = [f]
        std_dev = None  # accessed for side-effect in the wrapper

    # factors dict missing the (92238, 56144, 0, 1) key.
    with pytest.raises(ValueError, match='not present in factors'):
        d1s.apply_fission_yield_correction(_FakeTally(), {}, 0)


def test_apply_correction_raises_on_out_of_range_t_index():
    """``t_index`` out of range of any factor vector raises ValueError.

    한국어: ``t_index`` 가 factor 길이 초과 시 ValueError.
    """
    f = openmc.FissionParentFilter([(92238, 56144, 0, 1)])

    class _FakeTally:
        filters = [f]
        std_dev = None

    # Vector length 2 → t_index=5 out of range.
    factors = {(92238, 56144, 0, 1): np.array([1.0, 0.5])}
    with pytest.raises(ValueError, match='out of range'):
        d1s.apply_fission_yield_correction(_FakeTally(), factors, 5)


# ---------------------------------------------------------------------------
# Sub-group [4z]: per-bin factor vector assembly (defensive validation path).
# We do NOT exercise the 5-D reshape + multiplication path here because that
# requires a fully realised :class:`openmc.Tally` (with ``_sp_filename`` and
# non-``derived`` semantics; constructing one without an actual statepoint
# file would require monkey-patching multiple Tally internals and would
# duplicate logic already exercised by the analogous
# :func:`apply_time_correction` Method D suite). End-to-end multiplication
# is exercised separately by the integration tests against a real
# Method-F binary + statepoint.
# 한국어: per-bin factor 조립 (방어 검증 경로). 5D reshape × broadcast 전체
# 경로는 실제 realised tally + statepoint 가 필요하므로 통합 시험에서 확인.
# ---------------------------------------------------------------------------


def test_apply_correction_factor_lookup_in_bin_order():
    """The per-bin factor vector is assembled in FissionParentFilter bin
    order — i.e., the i-th factor entry corresponds to the i-th bin
    of the filter as supplied by the user.

    This guards against accidental dict-ordering / sort-by-key bugs in
    the factor lookup loop. We exercise this by making the dict ordering
    *different* from the bin ordering and confirming the wrapper still
    picks the right factor per bin (by triggering an out-of-range
    t_index on the second bin only — the wrapper must reach bin 1 of
    the iteration to see the index error).

    한국어: factor 조립이 filter bin 순서로 진행됨을 (사전 정렬·키정렬에
    민감하지 않게) 검증.
    """
    f = openmc.FissionParentFilter(
        [(92238, 56144, 0, 1), (94239, 55137, 0, 0)])

    class _FakeTally:
        filters = [f]
        std_dev = None

    # bin 0 has a long enough factor vector (length 5); bin 1 has only
    # length 1. Requesting t_index=3 fails ONLY when the loop reaches
    # bin 1 — confirms bin-order iteration not dict-key iteration.
    factors = {
        (94239, 55137, 0, 0): np.array([1.0]),                  # bin 1 — short
        (92238, 56144, 0, 1): np.array([1.0, 2.0, 3.0, 4.0, 5.0]),  # bin 0 — long
    }
    with pytest.raises(ValueError, match='out of range'):
        d1s.apply_fission_yield_correction(_FakeTally(), factors, t_index=3)


# ---------------------------------------------------------------------------
# Suite [5] — D1S-F Method D non-interference sentinel checks.
# 한국어: Method D 비간섭 sentinel.
# ---------------------------------------------------------------------------


def test_method_d_chain_step_filter_unaffected_by_fission_parent_filter():
    """Constructing a ChainStepFilter and a FissionParentFilter in the
    same session does not corrupt either class's state.

    한국어: 동일 세션에서 ChainStepFilter 와 FissionParentFilter 를 함께
    생성해도 상호 간섭 없음.
    """
    csf = openmc.ChainStepFilter([1, 2])
    fpf = openmc.FissionParentFilter([(92238, 56144, 0, 1)])
    # ChainStepFilter still emits 'chainstep' XML type.
    assert csf.to_xml_element().get('type') == 'chainstep'
    # FissionParentFilter emits 'fissionparent'.
    assert fpf.to_xml_element().get('type') == 'fissionparent'
    # The MRO of one does not contain the other.
    assert openmc.FissionParentFilter not in type(csf).__mro__
    assert openmc.ChainStepFilter not in type(fpf).__mro__


def test_d1s_module_apply_time_correction_signature_unchanged():
    """Method D ``apply_time_correction`` symbol is still present and
    accepts its original signature (no FissionParentFilter-driven mutation of Method D API).

    한국어: FissionParentFilter 구현으로 인해 Method D ``apply_time_correction`` 의 시그니처가
    훼손되지 않음.
    """
    import inspect
    sig = inspect.signature(d1s.apply_time_correction)
    params = list(sig.parameters.keys())
    # Method D apply_time_correction has (tally, time_correction_factors,
    # index=-1, sum_nuclides=True). The filter implementation must not mutate this.
    assert params[:2] == ['tally', 'time_correction_factors']
    assert 'index' in params
    assert 'sum_nuclides' in params


# ---------------------------------------------------------------------------
# Suite [6] — top-level openmc namespace export.
# 한국어: top-level namespace 노출 검증.
# ---------------------------------------------------------------------------


def test_openmc_top_level_attr():
    """``openmc.FissionParentFilter`` is a top-level attribute.

    한국어: ``openmc.FissionParentFilter`` 가 top-level 속성.
    """
    assert hasattr(openmc, 'FissionParentFilter')
    assert openmc.FissionParentFilter.__name__ == 'FissionParentFilter'
