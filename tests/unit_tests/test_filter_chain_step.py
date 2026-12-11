"""Unit tests for D1S-F Method D ChainStepFilter (Python + lib shim).

Developer: Sunghwan Yun
Institution: KAERI

Covers sub-suites [1] and [2]:

* Suite [1] — ``openmc.ChainStepFilter`` Python API: construction, integer
  bin validation, negative-sentinel rejection, XML serialization
  (``type='chainstep'``), XML round-trip, ParentNuclideFilter independence
  (new-class invariant), and filter-type-string parity with the C++
  factory string (``chainstep``).

* Suite [2] — ``openmc.lib`` shim: ``openmc.lib.ChainStepFilter`` import
  and ``_FILTER_TYPE_MAP['chainstep']`` dispatch wiring. C-API runtime
  invocation needs a D1SF-ON build and is **deliberately out of scope**
  for these unit tests; only the Python-side shim wiring is
  exercised here.

Conventions:

* Bilingual docstrings (English + Korean).
* No external dependencies beyond what ``openmc.filter`` already imports
  (``numpy``, ``lxml.etree``); ``pytest`` is the test harness. Following
  a standard-library-first dependency policy, reference comparisons are
  self-implemented using stdlib + numpy.
* Tests are pure Python — no MPI/OMP/transport (those belong to the
  integration tests run against a D1S-F build).
* Test functions are module-level (not nested in ``class Test*``) to
  conform to the upstream-OpenMC pytest.ini convention
  ``python_classes = NoThanks``.

References
----------
- ``openmc/filter.py`` L821-L918.
- ``openmc/lib/filter.py`` L557-L572, L667-L703
  (lib shim).

한국어 — 본 파일은 D1S-F Method D ``ChainStepFilter`` (Python + lib shim)
의 단위 시험. Suite [1] = Python 클래스 (생성/유효성/XML 왕복/신규 클래스
불변량/factory 문자열 일치); Suite [2] = ``openmc.lib`` shim (import +
``_FILTER_TYPE_MAP`` 등록). 전송 실행은 본 시험 범위 밖.
시험 함수는 모듈-수준 (클래스 미사용) — upstream OpenMC ``pytest.ini``
의 ``python_classes = NoThanks`` 관행 준수.
"""

from __future__ import annotations

import io
from xml.etree import ElementTree as _ET_std  # stdlib for sanity (not used by openmc)

import lxml.etree as ET
import numpy as np
import pytest

import openmc
import openmc.lib


# ---------------------------------------------------------------------------
# Suite [1] — openmc.ChainStepFilter Python API
# ---------------------------------------------------------------------------
# Sub-group [1a]: ChainStepFilter construction + bin validation.
# 한국어: ChainStepFilter 생성과 bin 유효성 검사.


def test_construct_with_list_of_int():
    """A simple list of positive ints is accepted; bins round-trip.

    한국어: 양의 정수 리스트로 정상 생성 + bin 보존.
    """
    f = openmc.ChainStepFilter([1, 2])
    assert list(int(b) for b in f.bins) == [1, 2]
    assert f.num_bins == 2
    # ``short_name`` is the cross-language filter identifier; must lower
    # to the C++ factory token 'chainstep'.
    assert f.short_name == 'ChainStep'


def test_construct_with_single_int():
    """Scalar int promotes to a 1-element bin array (numpy semantics).

    한국어: 스칼라 정수도 1-요소 배열로 수용.
    """
    f = openmc.ChainStepFilter(3)
    assert f.num_bins == 1
    assert int(f.bins[0]) == 3


def test_construct_with_numpy_int_array():
    """numpy integer arrays (e.g., from HDF5) are accepted.

    한국어: numpy 정수 배열 (HDF5 읽기 결과) 도 허용.
    """
    bins = np.asarray([1, 2, 3], dtype=np.int64)
    f = openmc.ChainStepFilter(bins)
    assert list(int(b) for b in f.bins) == [1, 2, 3]


def test_reject_float_bins():
    """Non-integer bins are rejected by ``check_iterable_type``.

    한국어: 부동소수 bin 거부.
    """
    with pytest.raises((TypeError, ValueError)):
        openmc.ChainStepFilter([1.5, 2.5])


def test_reject_negative_one_sentinel():
    """``-1`` is reserved as the unset sentinel; supplying it raises
    ``ValueError`` per ``filter.py`` L910-L915 contract.

    한국어: ``-1`` 은 unset sentinel — 사용자 입력 시 ValueError.
    """
    with pytest.raises(ValueError, match='sentinel'):
        openmc.ChainStepFilter([-1])


def test_reject_negative_one_among_valid():
    """``-1`` mixed with valid bins still raises.

    한국어: 정상 bin 과 ``-1`` 혼합 시에도 거부.
    """
    with pytest.raises(ValueError, match='sentinel'):
        openmc.ChainStepFilter([1, -1, 2])


# ---------------------------------------------------------------------------
# Sub-group [1b]: to_xml_element / from_xml_element round-trip.
# 한국어: XML 직렬화·역직렬화 왕복.
# ---------------------------------------------------------------------------


def test_to_xml_element_type_is_chainstep():
    """The XML ``type`` attribute equals the C++ factory string.

    한국어: XML ``type`` 속성 = C++ factory 문자열 ``chainstep``.
    """
    f = openmc.ChainStepFilter([1, 2])
    elem = f.to_xml_element()
    assert elem.get('type') == 'chainstep'
    # filter_id is set (auto-generated if not supplied)
    assert int(elem.get('id')) == f.id
    # bins subelement contains '1 2'
    bins_subelem = elem.find('bins')
    assert bins_subelem is not None
    # Space-delimited integer string (Filter.to_xml_element format)
    parts = bins_subelem.text.split()
    assert parts == ['1', '2']


def test_xml_roundtrip_reconstructs_chain_step_filter():
    """XML emit → parse yields a ChainStepFilter with identical bins.

    한국어: XML 출력 → 파싱이 동일 bin 의 ChainStepFilter 재구성.
    """
    original = openmc.ChainStepFilter([1, 2])
    elem = original.to_xml_element()

    # Round-trip via Filter.from_xml_element (the dispatcher that selects
    # subclass based on the XML ``type`` attribute).
    reconstructed = openmc.Filter.from_xml_element(elem)

    assert isinstance(reconstructed, openmc.ChainStepFilter)
    assert list(int(b) for b in reconstructed.bins) == [1, 2]
    assert reconstructed.id == original.id


def test_xml_roundtrip_preserves_bin_order():
    """Bin order ``[3, 1, 2]`` is preserved through XML round-trip.

    한국어: 출력 bin 순서 보존.
    """
    original = openmc.ChainStepFilter([3, 1, 2])
    elem = original.to_xml_element()
    reconstructed = openmc.Filter.from_xml_element(elem)
    assert list(int(b) for b in reconstructed.bins) == [3, 1, 2]


def test_xml_roundtrip_via_lxml_bytestring():
    """End-to-end string round-trip (mimics writing/reading XML file).

    한국어: lxml 바이트 문자열 경유 end-to-end 왕복.
    """
    f = openmc.ChainStepFilter([1, 2, 3])
    xml_bytes = ET.tostring(f.to_xml_element())
    # Parse back from the byte string.
    elem = ET.fromstring(xml_bytes)
    # ChainStepFilter.from_xml_element falls through to Filter base
    # which dispatches via type. Call the dispatcher.
    reconstructed = openmc.Filter.from_xml_element(elem)
    assert isinstance(reconstructed, openmc.ChainStepFilter)
    assert list(int(b) for b in reconstructed.bins) == [1, 2, 3]


# ---------------------------------------------------------------------------
# Sub-group [1c]: New-class invariant — ChainStepFilter is a NEW class, NOT an
# extension of ParentNuclideFilter. This guards against drift.
# 한국어: 신규 클래스 결정 — ChainStepFilter 는 ParentNuclideFilter
# 의 확장이 아닌 신규 독립 클래스.
# ---------------------------------------------------------------------------


def test_is_not_instance_of_parent_nuclide_filter():
    """Instance check: ChainStepFilter is not ParentNuclideFilter.

    한국어: 인스턴스 검사.
    """
    f = openmc.ChainStepFilter([1, 2])
    assert not isinstance(f, openmc.ParentNuclideFilter)


def test_parent_nuclide_filter_not_in_mro():
    """MRO check: ParentNuclideFilter not in inheritance chain.

    한국어: MRO 검사 — 상속 사슬에 ParentNuclideFilter 없음.
    """
    assert openmc.ParentNuclideFilter not in type(
        openmc.ChainStepFilter([1])
    ).__mro__


def test_chain_step_filter_inherits_from_base_filter_directly():
    """Direct base is ``Filter`` (or another Filter-base subclass),
    per ``filter.py`` L821: ``class ChainStepFilter(Filter):``.

    한국어: 직속 부모 = ``Filter`` (filter.py L821 ``class
    ChainStepFilter(Filter):`` 직접 상속).
    """
    # The direct parent of ChainStepFilter is Filter (per filter.py L821).
    assert openmc.Filter in openmc.ChainStepFilter.__mro__
    # And ChainStepFilter is registered with the FilterMeta-derived
    # short_name machinery.
    assert openmc.ChainStepFilter.short_name == 'ChainStep'


# ---------------------------------------------------------------------------
# Sub-group [1d]: Factory string parity — the Python short_name lower-cases
# to the C++ filter factory string ``chainstep``. Drift
# causes a chainstep XML type mismatch.
# 한국어: Python ``short_name`` 의 소문자화가 C++ factory 문자열과 일치.
# ---------------------------------------------------------------------------


def test_short_name_lower_equals_chainstep():
    """``ChainStep`` → ``chainstep``.

    한국어: ``ChainStep`` 의 ``.lower()`` 가 ``chainstep``.
    """
    assert openmc.ChainStepFilter.short_name.lower() == 'chainstep'


def test_chainstep_in_filter_types_tuple():
    """``_FILTER_TYPES`` includes ``'chainstep'`` per filter.py L33.

    한국어: ``openmc.filter._FILTER_TYPES`` 에 ``'chainstep'`` 등록.
    """
    # The module-level _FILTER_TYPES tuple registers known filter types.
    # Drift here would cause a chainstep XML type mismatch.
    from openmc.filter import _FILTER_TYPES  # noqa: WPS433 - test scope
    assert 'chainstep' in _FILTER_TYPES


def test_xml_type_attribute_matches_factory_string():
    """The XML ``type`` attribute equals ``chainstep`` exactly.

    한국어: XML ``type`` 속성 = ``chainstep`` 정확히 일치.
    """
    f = openmc.ChainStepFilter([1])
    elem = f.to_xml_element()
    # Hard requirement — drift → chainstep XML type mismatch.
    assert elem.get('type') == 'chainstep'


# ---------------------------------------------------------------------------
# Suite [2] — openmc.lib (C-API) shim
# ---------------------------------------------------------------------------
# Sub-group [2a]: openmc.lib.ChainStepFilter shim wiring.
#
# The shim is exercised at Python level only; running the C-API
# ``filter_create('chainstep', …)`` requires a D1SF-ON binary and is
# left to the integration tests run against that binary.
#
# 한국어: ``openmc.lib`` shim 의 Python-레벨 wiring 시험. 실제 C-API
# 호출은 D1SF-ON 바이너리가 필요하므로 그 바이너리로 돌리는 통합 시험의 범위.


def test_import_lib_chain_step_filter():
    """The shim class is importable from openmc.lib.

    한국어: ``openmc.lib.ChainStepFilter`` import 가능.
    """
    from openmc.lib import ChainStepFilter as LibCSF
    assert LibCSF is not None
    # Filter base provides .filter_type attribute used by _get_filter().
    assert LibCSF.filter_type == 'chainstep'


def test_filter_type_map_dispatch_chainstep():
    """``_FILTER_TYPE_MAP['chainstep']`` resolves to the lib shim class.

    한국어: ``_FILTER_TYPE_MAP['chainstep']`` 매핑이 shim 클래스로 분해.
    """
    from openmc.lib.filter import _FILTER_TYPE_MAP, ChainStepFilter
    assert _FILTER_TYPE_MAP['chainstep'] is ChainStepFilter


def test_lib_chain_step_filter_is_filter_subclass():
    """The shim inherits from the lib-level Filter base.

    한국어: shim 이 lib-레벨 Filter 의 하위 클래스.
    """
    from openmc.lib.filter import ChainStepFilter as LibCSF, Filter as LibFilter
    assert issubclass(LibCSF, LibFilter)


def test_lib_chainstepfilter_in_module_all_or_namespace():
    """The shim symbol is exposed through the lib filter namespace.

    한국어: shim 이 lib filter 네임스페이스를 통해 노출됨.
    """
    import openmc.lib.filter as lib_filter_mod
    # Must be a top-level attribute.
    assert hasattr(lib_filter_mod, 'ChainStepFilter')


# ---------------------------------------------------------------------------
# Lightweight regression smoke (symbol-surface integrity).
# Heavier smokes (combined imports, attribute presence) are kept here for
# co-location with the filter-side surface area.
# 한국어: 심볼 표면 무결성 회귀.
# ---------------------------------------------------------------------------


def test_openmc_top_level_attr():
    """``openmc.ChainStepFilter`` is a top-level attribute (suite [7]).

    한국어: ``openmc.ChainStepFilter`` 가 top-level 속성.
    """
    assert hasattr(openmc, 'ChainStepFilter')


def test_chain_step_filter_recursive_subclass_of_filter():
    """ChainStepFilter is discovered by ``Filter._recursive_subclasses``
    (the same machinery ``from_hdf5`` uses to dispatch).

    한국어: ``Filter._recursive_subclasses`` 가 ChainStepFilter 를 인식.
    """
    # Triggers a sanity walk through the subclass discovery tree.
    subclasses = openmc.Filter._recursive_subclasses()
    assert openmc.ChainStepFilter in subclasses
