"""Integration tests — Method F FissionParentFilter storage round-trip.

Developer: Sunghwan Yun
Institution: KAERI

Integration-level verification of the ``openmc.FissionParentFilter``
sparse composite-tuple storage, focused on the cross-boundary serialization
paths that the C++ ``FissionParentFilter::to_statepoint`` / ``from_xml``
and the Python wrapper jointly define:

  * sparse composite-tuple in-memory representation is ``(N, 4)`` — NOT a
    dense ``N_alpha * N_K * N_L * N_E`` tensor;
  * XML round-trip via the 4*N flat-int ``<bins>`` schema preserves tuple
    identity and order;
  * statepoint HDF5 read-back: a synthetic HDF5 group mimicking the C++
    ``to_statepoint`` output (``type`` = "fissionparent", ``n_bins``,
    ``bins`` = 4*N flat int) reconstructs the exact tuple set via
    ``FissionParentFilter.from_hdf5``;
  * tuple -> bin index lookup parity: the order of reconstructed bins
    matches the order written, so a (alpha, K, L, E_b) tuple maps back to
    the same bin index it occupied before serialization (this is the
    Python-side analog of the C++ ``get_all_bins`` map_ lookup the Catch2
    test exercises on the native side).

These tests ASSERT existing FissionParentFilter behaviour. They add NO
production code, NO physics (integration tests + provenance ONLY).

Gating: ``pytest.importorskip`` on ``openmc`` and ``h5py`` — no transport,
no Method-F binary required (the Python wrapper + serialization is uniform
across build variants).

Conventions:
  * Bilingual docstrings (English + Korean).
  * Module-level test functions (no ``Test*`` classes).
  * Pure Python — no MPI / OMP / transport.
  * stdlib + project deps only (numpy, h5py, lxml already required by openmc).

References
----------
- Production: openmc/filter.py FissionParentFilter;
  C++ src/tallies/filter_fission_parent.cpp::to_statepoint.

한국어
------
``openmc.FissionParentFilter`` sparse 복합튜플 저장의 통합 왕복
검증: (N,4) sparse 표현, 4*N flat-int XML 왕복, C++ to_statepoint 형식을
모사한 HDF5 그룹의 ``from_hdf5`` 재구성, 튜플->bin index 조회 동일성.
기존 FissionParentFilter 거동을 ASSERT 만 하며 생산 코드/물리 변경 없음.
"""
from __future__ import annotations

import lxml.etree as ET
import numpy as np
import pytest

openmc = pytest.importorskip("openmc")
h5py = pytest.importorskip("h5py")


_SAMPLE_TUPLES = [
    (922350, 551370, 0, 1),  # U235  -> Cs137, line 0, E_b 1
    (922350, 531350, 2, 1),  # U235  -> I135,  line 2, E_b 1
    (942390, 561400, 1, 0),  # Pu239 -> Ba140, line 1, E_b 0
]


def test_in_memory_shape_is_sparse_N_by_4():
    """In-memory bins are a sparse (N, 4) int array, not a dense tensor.

    한국어: 메모리 내 bins 는 sparse (N, 4) int 배열 (dense 텐서 아님).
    """
    f = openmc.FissionParentFilter(_SAMPLE_TUPLES)
    bins = np.asarray(f.bins)
    assert bins.shape == (3, 4)
    assert bins.dtype.kind == "i"
    # num_bins is the tuple count N (= 3), not 4*N.
    assert f.num_bins == 3


def test_xml_roundtrip_preserves_tuple_set_and_order():
    """XML round-trip (4*N flat-int) preserves tuples and their order.

    한국어: 4*N flat-int XML 왕복이 튜플 집합과 순서를 보존.
    """
    original = openmc.FissionParentFilter(_SAMPLE_TUPLES, filter_id=7)
    elem = original.to_xml_element()
    # Serialize/deserialize through an lxml bytestring (end-to-end).
    xml_bytes = ET.tostring(elem)
    reparsed = ET.fromstring(xml_bytes)
    reconstructed = openmc.FissionParentFilter.from_xml_element(reparsed)

    orig_bins = np.asarray(original.bins)
    recon_bins = np.asarray(reconstructed.bins)
    assert recon_bins.shape == orig_bins.shape
    assert np.array_equal(recon_bins, orig_bins)
    assert reconstructed.id == 7


def test_xml_bins_text_is_flat_4N_int():
    """The XML <bins> text node is a 4*N flat-int sequence (C++ parser parity).

    한국어: XML <bins> 텍스트는 4*N flat int (C++ from_xml 파서와 동일 스키마).
    """
    f = openmc.FissionParentFilter(_SAMPLE_TUPLES)
    elem = f.to_xml_element()
    bins_node = elem.find("bins")
    assert bins_node is not None
    flat = [int(tok) for tok in bins_node.text.split()]
    assert len(flat) == 4 * 3
    # First tuple appears first in the flat array (grouped consecutively).
    assert flat[0:4] == [922350, 551370, 0, 1]


def test_statepoint_hdf5_readback(tmp_path):
    """Reconstruct from a synthetic HDF5 group mimicking C++ to_statepoint.

    The C++ ``FissionParentFilter::to_statepoint`` writes:
        type    = "fissionparent"
        n_bins  = N
        bins    = 4*N flat int   (grouped (alpha, K, L, E_b) consecutively)
    We build that exact group and verify ``from_hdf5`` reconstructs the
    same (N, 4) tuple set + num_bins.

    한국어: C++ to_statepoint 출력 형식의 HDF5 그룹을 합성하여
    ``from_hdf5`` 가 동일 튜플 집합과 num_bins 를 재구성하는지 확인.
    """
    n = len(_SAMPLE_TUPLES)
    flat = np.asarray(_SAMPLE_TUPLES, dtype=int).reshape(-1)  # 4*N flat int

    sp_path = tmp_path / "synthetic_statepoint.h5"
    with h5py.File(sp_path, "w") as fh:
        grp = fh.create_group("filter 13")
        grp.create_dataset("type", data=np.bytes_("fissionparent"))
        grp.create_dataset("n_bins", data=np.int32(n))
        grp.create_dataset("bins", data=flat.astype(np.int32))

    with h5py.File(sp_path, "r") as fh:
        recon = openmc.FissionParentFilter.from_hdf5(fh["filter 13"])

    recon_bins = np.asarray(recon.bins)
    assert recon_bins.shape == (n, 4)
    assert np.array_equal(recon_bins, np.asarray(_SAMPLE_TUPLES, dtype=int))
    assert recon.num_bins == n
    assert recon.id == 13


def test_tuple_to_bin_index_lookup_parity():
    """Each tuple maps back to the bin index it occupied (lookup parity).

    This is the Python-side analog of the C++ ``map_`` lookup that the
    Catch2 ``get_all_bins`` test exercises natively: after a round-trip, the
    i-th tuple is still at bin index i, so a consumer looking up a tuple's
    position recovers the same index used during banking / correction.

    한국어: 각 튜플이 직렬화 전 bin index 로 동일하게 매핑됨 (C++ map_ 조회
    의 Python 측 대응).
    """
    original = openmc.FissionParentFilter(_SAMPLE_TUPLES)
    elem = original.to_xml_element()
    recon = openmc.FissionParentFilter.from_xml_element(elem)

    recon_bins = [tuple(int(x) for x in row) for row in np.asarray(recon.bins)]
    for i, tup in enumerate(_SAMPLE_TUPLES):
        assert recon_bins[i] == tup
        # index recovered by linear search equals the stored ordinal i.
        assert recon_bins.index(tup) == i


def test_empty_filter_roundtrip():
    """An empty (zero-bin) filter round-trips to an empty (0, 4) array.

    한국어: 빈(0-bin) 필터는 (0, 4) 빈 배열로 왕복.
    """
    f = openmc.FissionParentFilter([])
    assert np.asarray(f.bins).shape == (0, 4)
    assert f.num_bins == 0

    elem = f.to_xml_element()
    recon = openmc.FissionParentFilter.from_xml_element(elem)
    assert np.asarray(recon.bins).shape == (0, 4)
    assert recon.num_bins == 0


def test_dense_tensor_not_allocated_for_large_sparse_support():
    """A large-cardinality axis set with tiny actual support stays sparse.

    Supplying tuples drawn from a notionally huge index space (alpha in
    {U235, Pu239}; K up to 6-digit ZAI; L, E_b indices) must store ONLY the
    supplied tuples (here 3) — never a dense N_alpha*N_K*N_L*N_E tensor.
    This certifies the sparse-storage memory contract at the Python
    wrapper level.

    한국어: 거대한 인덱스 공간에서 소수 튜플만 공급해도 dense 텐서를
    할당하지 않고 공급된 튜플만 저장 (sparse 저장 메모리 계약).
    """
    f = openmc.FissionParentFilter(_SAMPLE_TUPLES)
    # The storage element count is exactly 4*N (= 12), not the dense
    # tensor cardinality of the spanned index space.
    assert np.asarray(f.bins).size == 4 * len(_SAMPLE_TUPLES)
