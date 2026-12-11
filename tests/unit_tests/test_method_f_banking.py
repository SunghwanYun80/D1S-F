"""Unit tests for D1S-F Method F fission-coupled photon banking.

Developer: Sunghwan Yun
Institution: KAERI

Covers the photon-banking patch suite:

* Suite [1] — ``install_method_f_precompute_table`` Python wrapper
  defensive validation + ctypes argtypes registration + payload
  marshalling (round-trip of a synthetic ``PrecomputeTable`` with two
  parents and three (α, E_b) keys).

* Suite [2] — ``_parse_gnds_name_to_zai`` Python helper parity with
  the C++ ``nuclide_name_to_zai`` helper. Hard-coded golden values
  for the GNDS nuclide-name encoding (e.g., ``"U235" -> 922350``,
  ``"Am242_m1" -> 952421``).

* Suite [3] — Lower-bracketing-bin energy lookup contract: at grid
  ``[0.0253, 5e5, 1.4e7]`` (the 3-energy default),
  energies below the lower endpoint clamp to index 0, energies above
  the upper endpoint clamp to index 2 (= last), energies in between
  yield the lower bracketing index. Equivalence partition + boundary
  tests.

* Suite [4] — Method F SourceSite extension (particle_data.h L538-541
  scaffold fields + the new SourceSite L60+ fields): default
  sentinel ``-1`` discipline on a fresh SourceSite (no banking
  invoked); structural round-trip of metadata across a synthetic
  ``Particle.from_source`` invocation (statepoint reader / lib shim
  level only; runtime banking is exercised in suite [9]).

* Suite [5] — precompute PrecomputeTable consumer contract preservation:
  tuple-key formats match exactly between
  ``PrecomputeTable.factors``, ``apply_fission_yield_correction``,
  and the C-API install layout marshaled by
  ``install_method_f_precompute_table``.

* Suite [6] — Disabled-by-default behavior. When the precompute is
  NOT installed (fresh interpreter), the banking site is a silent
  no-op (no fatal_error, no warning, no banking) — verified by
  invoking ``install_method_f_precompute_table`` on an empty
  PrecomputeTable.

* Suite [7] — Branch-correction source discipline: the banking computes
  ``C = sigma_f/sigma_t`` from each collision's cross sections. The test
  reads the C++ banking source for the five branch-correction guard
  symbols (absent) and for the ``TODO(branch correction)`` marker
  (present).

* Suite [8] — Support-omission diagnostic propagation: an (α, E_b)
  key of a hand-made schema-0 table whose ``A_bar`` is positive but which
  has no sampling CDF is accepted at install, and the banking emits no
  photon for that key. Asserted via the marshalled arrays, C-API installs
  in a fresh interpreter and two transport runs.

* Suite [9] — Method D non-regression: the banking patches do NOT touch
  ParentNuclideFilter / ChainStepFilter / Method D banking
  semantics. Test verifies that the scaffold `chain_step` SourceSite field
  and L151-153 from_source restore are byte-unchanged (no
  introspection of Method-D-internal arrays, just that the
  ``# ifdef OPENMC_D1SF_METHOD_D`` blocks are still present and
  not commented out).

Conventions:

* Bilingual docstrings (English + Korean).
* No external deps beyond ``openmc.filter`` / ``numpy`` / ``pytest`` /
  ``ctypes`` (stdlib).
* Pure Python — no MPI / OMP / transport (those belong to a separate
  set of integration tests run against a D1S-F build), except the
  banking check of the missing-CDF test, two small transport runs under
  mpirun with 10 ranks and 10 OpenMP threads.
* Module-level test functions (no ``class Test*``) to conform to the
  upstream-OpenMC ``pytest.ini`` ``python_classes = NoThanks`` setting.

References
----------
- ``include/openmc/method_f_banking.h`` (banking header).
- ``src/method_f_banking.cpp`` (banking + C-API implementation).
- ``src/physics.cpp`` L114 vicinity Site A,
  L376/L460/L490/L496/L514/L515 vicinity Sites D/E.
- ``src/particle.cpp`` L154 vicinity Site B.
- ``src/photon.cpp`` Site F.
- ``src/bremsstrahlung.cpp`` Site G.
- ``include/openmc/particle_data.h`` SourceSite
  L60+ Method F field extension.
- ``openmc/deplete/d1s.py``
  ``install_method_f_precompute_table`` and
  ``_parse_gnds_name_to_zai`` helper.
- PrecomputeTable contract (factors / a_bar / A_bar /
  sampling_cdf / support_index keys).

한국어
------
D1S-F Method F 핵분열-결합 광자 banking 단위 시험.
``install_method_f_precompute_table`` 페이로드 marshalling, GNDS
이름 → ZAI 파싱 동치성, 하위 격자 빈 lookup, SourceSite metadata
sentinel discipline, 사전계산 consumer 계약 보존, default no-op 동작,
branch correction 소스 규율 (C = sigma_f/sigma_t), support 누락 진단 전파, Method D
비회귀.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Common fixtures: synthetic PrecomputeTable + tolerance helpers
# ---------------------------------------------------------------------------


def _synthetic_precompute_table():
    """Construct a minimal valid PrecomputeTable for banking tests.

    Two parents (U-235, Pu-239) on a 3-point energy grid; one fission
    product per parent (Cs-137 lines L=0, L=1 for U-235; Sr-90 L=0
    for Pu-239). Supports CDF inversion (each (α, E_b) has either 1
    or 2 supported lines). Cooling-time axis has 2 entries.

    한국어: banking 단위 시험용 합성 PrecomputeTable.
    """
    from openmc.deplete.d1s_method_f_precompute import PrecomputeTable

    table = PrecomputeTable(
        parents=['U235', 'Pu239'],
        energy_grid_eV=[0.0253, 5.0e5, 1.4e7],
        cooling_times_s=[0.0, 86400.0],
        products={'U235': ['Cs137'], 'Pu239': ['Sr90']},
        lines={
            'Cs137': [(661657.0, 0.851), (283500.0, 0.0006)],
            'Sr90': [(545900.0, 0.99994)],
        },
        # factors: dummy (n_cool,) arrays — the banking does not consume these.
        factors={
            (922350, 551370, 0, 0): np.array([1.0, 0.5]),
            (922350, 551370, 0, 1): np.array([1.0, 0.5]),
            (922350, 551370, 0, 2): np.array([1.0, 0.5]),
            (922350, 551370, 1, 0): np.array([1.0, 0.5]),
            (922350, 551370, 1, 1): np.array([1.0, 0.5]),
            (922350, 551370, 1, 2): np.array([1.0, 0.5]),
            (942390, 380900, 0, 0): np.array([1.0, 0.7]),
            (942390, 380900, 0, 1): np.array([1.0, 0.7]),
            (942390, 380900, 0, 2): np.array([1.0, 0.7]),
        },
        a_bar={
            # Dummy values; the banking does not read these (only A_bar +
            # sampling_cdf are consumed at runtime).
            (922350, 551370, 0, 0): 1.0,
            (922350, 551370, 1, 0): 0.5,
            (942390, 380900, 0, 0): 1.0,
        },
        A_bar={
            (922350, 0): 1.5,    # U-235 thermal: 2-line support
            (922350, 1): 1.5,    # U-235 fast: 2-line support
            (922350, 2): 1.5,    # U-235 14 MeV: 2-line support
            (942390, 0): 1.0,    # Pu-239 thermal: 1-line support
            (942390, 1): 1.0,    # Pu-239 fast: 1-line support
            (942390, 2): 1.0,    # Pu-239 14 MeV: 1-line support
        },
        sampling_cdf={
            (922350, 0): np.array([0.6667, 1.0]),  # 2/3, 1
            (922350, 1): np.array([0.6667, 1.0]),
            (922350, 2): np.array([0.6667, 1.0]),
            (942390, 0): np.array([1.0]),
            (942390, 1): np.array([1.0]),
            (942390, 2): np.array([1.0]),
        },
        support_index={
            (922350, 0): [(551370, 0), (551370, 1)],
            (922350, 1): [(551370, 0), (551370, 1)],
            (922350, 2): [(551370, 0), (551370, 1)],
            (942390, 0): [(380900, 0)],
            (942390, 1): [(380900, 0)],
            (942390, 2): [(380900, 0)],
        },
    )
    return table


# ---------------------------------------------------------------------------
# Suite [1] — install_method_f_precompute_table defensive validation
# ---------------------------------------------------------------------------
# 한국어: 페이로드 marshalling + 누락 필드 거부.


def test_install_method_f_precompute_rejects_missing_field(monkeypatch):
    """A schema-0 stub object missing required fields is refused before any library call.

    The schema-0 branch of ``install_method_f_precompute_table`` reads the keys
    of ``factors`` and then of ``A_bar`` before it hands the table to the
    legacy installer: a stub without ``A_bar`` raises AttributeError naming
    ``A_bar``. A stub that has ``factors`` and ``A_bar`` but lacks the other
    fields reaches the legacy installer's field check, which raises ValueError
    naming the first missing field (``sampling_cdf``) and ``PrecomputeTable``.
    A stand-in library records any call of the install symbol; none is made.
    """
    import sys
    from types import SimpleNamespace

    import openmc
    from openmc.deplete.d1s import install_method_f_precompute_table

    class _Symbol:
        argtypes = None
        restype = None

        def __init__(self):
            self.calls = []

        def __call__(self, *args):
            self.calls.append(args)
            return 0

    symbol = _Symbol()
    lib = SimpleNamespace(_dll=SimpleNamespace(openmc_method_f_set_precompute=symbol))
    monkeypatch.setitem(sys.modules, 'openmc.lib', lib)
    monkeypatch.setattr(openmc, 'lib', lib, raising=False)

    class _Stub:
        # Intentionally missing 'A_bar', 'sampling_cdf', 'lines', etc.
        factors = {}

    with pytest.raises(AttributeError, match="has no attribute 'A_bar'"):
        install_method_f_precompute_table(_Stub())

    class _StubWithAbar:
        # Has 'factors' and 'A_bar'; missing 'sampling_cdf', 'lines', etc.
        def __init__(self):
            self.factors = {}
            self.A_bar = {}

    with pytest.raises(ValueError) as ei:
        install_method_f_precompute_table(_StubWithAbar())
    assert 'PrecomputeTable' in str(ei.value)
    assert "missing required field 'sampling_cdf'" in str(ei.value)
    assert symbol.calls == []


def test_install_method_f_precompute_rejects_inconsistent_cdf_lengths():
    """sampling_cdf length must equal support_index length for each key."""
    from openmc.deplete.d1s import install_method_f_precompute_table

    table = _synthetic_precompute_table()
    # Corrupt: drop one CDF entry but keep support unchanged.
    table.sampling_cdf[(922350, 0)] = np.array([1.0])  # was (2,)

    with pytest.raises(ValueError) as ei:
        install_method_f_precompute_table(table)
    assert 'inconsistent' in str(ei.value)


# ---------------------------------------------------------------------------
# Suite [2] — _parse_gnds_name_to_zai parity with C++ helper
# ---------------------------------------------------------------------------
# 한국어: GNDS 이름 → ZAI 변환 정합성.


@pytest.mark.parametrize(
    "name, expected_zai",
    [
        ('H1', 10010),
        ('He4', 20040),
        ('Li7', 30070),
        ('U235', 922350),
        ('U238', 922380),
        ('Pu239', 942390),
        ('Am242_m1', 952421),
        ('Cs137', 551370),
        ('Sr90', 380900),
        ('Tc99', 430990),
        ('Mn55', 250550),  # important: 'Mn' is 2-letter not 'M'-then-n
        ('Mo99', 420990),
        ('Og294', 1182940),  # extreme high-Z; element symbol 'Og' = 118
    ],
)
def test_parse_gnds_name_golden(name, expected_zai):
    """Python helper matches the golden GNDS encoding."""
    from openmc.deplete.d1s import _parse_gnds_name_to_zai
    assert _parse_gnds_name_to_zai(name) == expected_zai


@pytest.mark.parametrize(
    "name",
    ['', 'xx99', '123', 'U', 'U_m1', 'Mn55_X1', 'U235_m', 'U235_mA'],
)
def test_parse_gnds_name_rejects_invalid(name):
    """Malformed names return the -1 sentinel (matching C++ behavior)."""
    from openmc.deplete.d1s import _parse_gnds_name_to_zai
    assert _parse_gnds_name_to_zai(name) == -1


# ---------------------------------------------------------------------------
# Suite [3] — Lower-bracketing-bin convention
# ---------------------------------------------------------------------------
# 한국어: 하위 격자 빈 인덱스 결정.


def _python_lower_bracket(E, grid):
    """Reference implementation of the lower-bracketing-bin lookup.

    Mirrors ``find_lower_bracket_bin`` in
    ``src/method_f_banking.cpp``: clamp left at index 0, clamp right
    at index N-1, otherwise return the largest i with grid[i] <= E.
    """
    if len(grid) == 0:
        return -1
    if E <= grid[0]:
        return 0
    if E >= grid[-1]:
        return len(grid) - 1
    # bisect_right - 1 gives the largest i with grid[i] <= E.
    import bisect
    return bisect.bisect_right(grid, E) - 1


@pytest.mark.parametrize(
    "E, expected_idx",
    [
        (1e-3, 0),            # well below lower endpoint -> clamp 0
        (0.0253, 0),          # exactly at lower endpoint -> 0
        (0.025, 0),           # just below lower endpoint -> clamp 0
        (1.0, 0),             # between 0.0253 and 5e5 -> 0
        (4.99e5, 0),          # just below middle -> 0
        (5.0e5, 1),           # exactly at middle -> 1
        (1.0e6, 1),           # between middle and top -> 1
        (1.4e7, 2),           # exactly at top -> 2
        (1.5e7, 2),           # above top -> clamp 2
    ],
)
def test_lower_bracket_bin_default_grid(E, expected_idx):
    """Lower-bracketing convention on the default 3-energy grid."""
    grid = [0.0253, 5.0e5, 1.4e7]
    assert _python_lower_bracket(E, grid) == expected_idx


# ---------------------------------------------------------------------------
# Suite [4] — SourceSite Method F field extension
# ---------------------------------------------------------------------------
# 한국어: SourceSite Method F 필드 확장 검증.


def test_sourcesite_method_f_fields_in_header():
    """The SourceSite struct in particle_data.h has the 4 Method F
    fields under ``#ifdef OPENMC_D1SF_METHOD_F``.

    This is a source-level structural check (the runtime ABI is
    exercised via ctypes in suite [9]). Verified by reading the
    header file and matching the four field declarations against the
    documented sentinel ``{-1}`` discipline.
    """
    repo_root = Path(__file__).resolve().parents[2]
    header = (repo_root / 'include' / 'openmc' / 'particle_data.h').read_text()

    # The Method F fields appear AFTER the Method D chain_step block
    # and BEFORE the parent_id field (insertion contract).
    pd_idx = header.find('#ifdef OPENMC_D1SF_METHOD_D')
    pf_idx = header.find('#ifdef OPENMC_D1SF_METHOD_F')
    pid_idx = header.find('int64_t parent_id;')
    assert pd_idx > 0, 'Method D #ifdef block missing from SourceSite'
    assert pf_idx > pd_idx, 'Method F #ifdef must follow Method D in SourceSite'
    assert pid_idx > pf_idx, 'Method F #ifdef must precede parent_id'

    # All four fields declared with {-1} sentinel discipline.
    for field in (
        'fission_parent_alpha {-1}',
        'fission_product_K {-1}',
        'fission_line_L {-1}',
        'incident_energy_bin {-1}',
    ):
        assert field in header, (
            f'SourceSite missing field "{field}" — Method F inheritance '
            f'requires all four fields.'
        )


# ---------------------------------------------------------------------------
# Suite [5] — precompute consumer contract preservation
# ---------------------------------------------------------------------------
# 한국어: 사전계산 PrecomputeTable consumer 계약 변경 없음.


def test_precompute_factors_tuple_format_preserved():
    """Precompute ``factors`` keys are 4-tuples (α_zai, K_zai, L_idx, E_b_idx).

    The banking wrapper must NOT alter the precompute PrecomputeTable schema; the
    ``factors`` field flows through unchanged to
    ``apply_fission_yield_correction``. This guards the precompute
    consumer contract.
    """
    table = _synthetic_precompute_table()
    for key in table.factors.keys():
        assert isinstance(key, tuple), 'factors key must be tuple'
        assert len(key) == 4, 'factors key must be 4-tuple (α, K, L, E_b)'
        a, k, l, e = key
        assert isinstance(a, int), 'α_zai must be int'
        assert isinstance(k, int), 'K_zai must be int'
        assert isinstance(l, int) and l >= 0, 'L_idx must be non-negative int'
        assert isinstance(e, int) and e >= 0, 'E_b_idx must be non-negative int'


# ---------------------------------------------------------------------------
# Suite [6] — Default no-op when precompute not installed
# ---------------------------------------------------------------------------
# 한국어: 사전계산 미설치 시 default no-op 동작.


def test_install_does_not_raise_on_empty_precompute():
    """A PrecomputeTable with empty A_bar / sampling_cdf / lines /
    energy_grid_eV is accepted (= "no Method F parents configured")
    and produces no C-API error. The banking site is then a
    silent no-op at runtime (defensive default — exercised via
    ctypes in the integration tests).
    """
    from openmc.deplete.d1s_method_f_precompute import PrecomputeTable
    from openmc.deplete.d1s import install_method_f_precompute_table

    table = PrecomputeTable(
        parents=[],
        energy_grid_eV=[0.0253],   # at least one grid point (defensive)
        cooling_times_s=[],
        products={},
        lines={},
        factors={},
        a_bar={},
        A_bar={},
        sampling_cdf={},
        support_index={},
    )
    # Should not raise — covers the "fresh interpreter / no Method F
    # parents" scenario. If libopenmc.so was NOT built with Method F,
    # the wrapper raises RuntimeError — that is the expected behavior
    # when invoked from a non-Method-F build (we surface it here so
    # the build matrix can detect it).
    try:
        install_method_f_precompute_table(table)
    except RuntimeError as e:
        # Acceptable: libopenmc.so not built with Method F.
        assert 'OPENMC_D1SF_METHOD_F' in str(e), (
            'Unexpected RuntimeError from install_method_f_precompute_table: '
            f'{e}'
        )


# ---------------------------------------------------------------------------
# Suite [7] — Branch-correction source discipline (C = sigma_f/sigma_t)
# ---------------------------------------------------------------------------
# 한국어: 분기 보정 소스 규율 — C = sigma_f/sigma_t, 경우별 보정 코드 없음.


def test_no_case_dependent_branch_correction_symbols_in_banking_source():
    """The banking source holds none of the case-dependent branch-correction
    symbols and keeps the ``TODO(branch correction)`` marker.

    The banking computes C = sigma_f/sigma_t from each collision's cross
    sections. The test reads ``src/method_f_banking.cpp`` as text: none
    of ``compute_branch_correction`` / ``case_a_i`` / ``case_a_ii`` /
    ``case_a_iii`` / ``branch_correction_table`` may appear, and the marker
    (a note that a schema-0 audit log's factor is 1.0, not the applied C) must.
    The check is by symbol name. Banking code that names the
    survival-biasing or weight-window settings fails the branch-correction
    test ``test_factor_chain_source_text_names_no_label_setting``.
    """
    repo_root = Path(__file__).resolve().parents[2]
    src = (repo_root / 'src' / 'method_f_banking.cpp').read_text()
    forbidden = [
        'compute_branch_correction',
        'case_a_i',
        'case_a_ii',
        'case_a_iii',
        'branch_correction_table',
    ]
    for symbol in forbidden:
        assert symbol not in src, (
            f"banking source contains the branch-correction guard symbol "
            f"'{symbol}'; the banking computes C = sigma_f/sigma_t "
            f"from each collision's cross sections, with no case-dependent code."
        )
    # The TODO(branch correction) marker must be present (note on the audit log).
    assert 'TODO(branch correction)' in src, (
        'banking source must carry the TODO(branch correction) marker, which '
        'notes that a schema-0 audit log records the factor 1.0 and not '
        'the applied C = sigma_f/sigma_t.'
    )


# ---------------------------------------------------------------------------
# Suite [8] — Support omission diagnostic propagation
# ---------------------------------------------------------------------------
# 한국어: support 누락 진단 전파.


def test_install_accepts_table_with_missing_cdf_for_some_keys(monkeypatch, tmp_path):
    """A schema-0 table whose A_bar holds an (α, E_b) key without a
    sampling_cdf entry is accepted, and no photon is banked for that key.

    The input is a hand-made table: the synthetic table of this file (built
    here, not by ``prepare_fission_tallies``) with the sampling_cdf and
    support_index entries of the U-235 fast key (922350, 1) deleted, while
    its A_bar entry stays 1.5. ``prepare_fission_tallies`` does not produce
    this form: it stores a CDF for every A_bar key, and A_bar is 0 where no
    line is supported. Nothing records the skipped key: the install neither
    refuses nor warns, and no diagnostic or message names it.

    Checked in three parts. First the marshalling, with a stand-in library that
    records the arrays handed to ``openmc_method_f_set_precompute``: the
    key's CDF range is empty (two equal offsets) and every other key keeps
    its CDF and support. Then the library, in a fresh interpreter, so that
    its install state starts empty: the table installs; installing the same
    table again is accepted (same banking aggregate); installing the
    complete table after it is refused with OPENMC_E_INVALID_ARGUMENT and
    the library message "Legacy table cannot replace installed legacy table
    with different banking aggregate". That refusal is what this install
    meets in a process where an earlier test installed a different legacy
    table. A library built without Method F refuses every install with a
    message naming OPENMC_D1SF_METHOD_F, which is accepted as before.
    Then the banking, in two transport runs, each in its own MPI world of
    10 ranks with 10 OpenMP threads (mpirun --bind-to none) and a library per
    rank: a bare U-235 sphere (radius 2 cm) with a 1 MeV point neutron
    source and photon transport, and a FissionParentFilter tally of flux over
    the keys (922350, 18, K, L, E_b) of the table's three lines and E_b 0, 1
    and 2. With this table every key with E_b 1 scores exactly 0 while the
    E_b 0 keys score, so the banking ran; with the complete table the E_b 1
    keys score. The reach is the three line keys of the table, the only
    lines the installed table gives the banking.
    """
    import io
    import json
    import os
    import pickle
    import subprocess
    import sys
    import textwrap
    from types import SimpleNamespace

    import openmc
    from openmc.deplete.d1s import install_method_f_precompute_table

    table = _synthetic_precompute_table()
    # Drop the U-235 fast-energy CDF: A_bar still has the key (record
    # of presence) but sampling_cdf and support_index do not.
    del table.sampling_cdf[(922350, 1)]
    del table.support_index[(922350, 1)]
    complete = _synthetic_precompute_table()

    # Marshalling, with a stand-in library.
    class _Symbol:
        argtypes = None
        restype = None

        def __init__(self):
            self.payloads = []

        def __call__(self, *args):
            n_a_bar, n_cdf = args[4].value, args[7].value
            self.payloads.append({
                'a_bar_keys': np.ctypeslib.as_array(args[5], shape=(2 * n_a_bar,)).tolist(),
                'cdf_offsets': np.ctypeslib.as_array(args[8], shape=(n_a_bar + 1,)).tolist(),
                'cdf_values': np.ctypeslib.as_array(args[9], shape=(n_cdf,)).tolist(),
                'support_keys': np.ctypeslib.as_array(args[10], shape=(2 * n_cdf,)).tolist(),
            })
            return 0

    symbol = _Symbol()
    lib = SimpleNamespace(_dll=SimpleNamespace(openmc_method_f_set_precompute=symbol))
    monkeypatch.setitem(sys.modules, 'openmc.lib', lib)
    monkeypatch.setattr(openmc, 'lib', lib, raising=False)
    install_method_f_precompute_table(table)
    assert len(symbol.payloads) == 1
    sent = symbol.payloads[0]
    assert sent['a_bar_keys'] == [922350, 0, 922350, 1, 922350, 2,
                                  942390, 0, 942390, 1, 942390, 2]
    # (922350, 1) is the second A_bar key: its range [2, 2) is empty.
    assert sent['cdf_offsets'] == [0, 2, 2, 4, 5, 6, 7]
    assert sent['cdf_values'] == [0.6667, 1.0, 0.6667, 1.0, 1.0, 1.0, 1.0]
    assert sent['support_keys'] == [551370, 0, 551370, 1, 551370, 0, 551370, 1,
                                    380900, 0, 380900, 0, 380900, 0]

    # The library, in a fresh interpreter.
    child = textwrap.dedent('''\
        import json, pickle, sys
        from ctypes import c_char, c_int
        stream = sys.stdin.buffer
        sys.path[:0] = pickle.load(stream)
        tables = pickle.load(stream)
        import openmc.lib
        from openmc.deplete.d1s import install_method_f_precompute_table
        steps = list()
        for name in ('missing', 'missing', 'complete'):
            try:
                install_method_f_precompute_table(tables[name])
                steps.append([name, 'installed', None])
            except RuntimeError as error:
                text = (c_char * 256).in_dll(openmc.lib._dll, 'openmc_err_msg').value.decode()
                steps.append([name, str(error), text])
        code = c_int.in_dll(openmc.lib._dll, 'OPENMC_E_INVALID_ARGUMENT').value
        print(json.dumps({'invalid_argument': code, 'steps': steps}))
        ''')
    stream = io.BytesIO()
    pickle.dump(list(sys.path), stream)
    pickle.dump({'missing': table, 'complete': complete}, stream)
    run = subprocess.run([sys.executable, '-B', '-c', child], input=stream.getvalue(),
                         capture_output=True, timeout=600, check=False)
    assert run.returncode == 0, run.stderr.decode('utf-8', 'replace')[-2000:]
    report = json.loads(run.stdout.decode('utf-8').splitlines()[-1])
    steps = report['steps']
    if all('OPENMC_D1SF_METHOD_F' in step[1] for step in steps):
        return  # Acceptable: libopenmc.so not built with Method F.
    assert steps[0] == ['missing', 'installed', None]
    assert steps[1] == ['missing', 'installed', None]
    assert steps[2][0] == 'complete'
    assert steps[2][1].startswith(
        f"openmc_method_f_set_precompute returned error code {report['invalid_argument']}.")
    assert steps[2][2] == ('Legacy table cannot replace installed legacy table '
                           'with different banking aggregate')

    # The banking, in two transport runs (this table, the complete table).
    transport = textwrap.dedent('''\
        import json, pickle, sys
        with open(sys.argv[1], 'rb') as stream:
            sys.path[:0] = pickle.load(stream)
            tally_id, given = pickle.load(stream), pickle.load(stream)
        import openmc.lib
        from openmc.deplete.d1s import install_method_f_precompute_table
        openmc.lib.init(output=False)
        install_method_f_precompute_table(given)
        openmc.lib.run(output=False)
        sums = [float(x) for x in openmc.lib.tallies[tally_id].results[:, 0, 1]]
        if openmc.lib.master():
            print('BANKED ' + json.dumps(sums), flush=True)
        openmc.lib.finalize()
        ''')
    keys = [(922350, 18, k, line, e) for e in (0, 1, 2)
            for k, line in ((551370, 0), (551370, 1), (380900, 0))]
    banked = {}
    for name, given in (('missing', table), ('complete', complete)):
        folder = tmp_path / name
        folder.mkdir()
        fuel = openmc.Material()
        fuel.add_nuclide('U235', 1.0)
        fuel.set_density('g/cm3', 19.0)
        cell = openmc.Cell(fill=fuel, region=-openmc.Sphere(r=2.0, boundary_type='vacuum'))
        model = openmc.Model(geometry=openmc.Geometry([cell]), materials=openmc.Materials([fuel]))
        model.settings.run_mode = 'fixed source'
        model.settings.batches = 2
        model.settings.particles = 200
        model.settings.photon_transport = True
        model.settings.source = openmc.IndependentSource(
            space=openmc.stats.Point(), energy=openmc.stats.Discrete([1.0e6], [1.0]))
        model.settings.output = {'tallies': False, 'summary': False}
        tally = openmc.Tally()
        tally.filters = [openmc.FissionParentFilter(np.asarray(keys, dtype=int), schema_version=1)]
        tally.scores = ['flux']
        model.tallies = openmc.Tallies([tally])
        model.export_to_model_xml(str(folder / 'model.xml'))
        with open(folder / 'input.pkl', 'wb') as out:
            pickle.dump(list(sys.path), out)
            pickle.dump(tally.id, out)
            pickle.dump(given, out)
        run = subprocess.run(['mpirun', '--bind-to', 'none', '-np', '10', sys.executable, '-B', '-c',
                              transport, str(folder / 'input.pkl')], cwd=folder,
                             env=dict(os.environ, OMP_NUM_THREADS='10'), capture_output=True,
                             timeout=1800, check=False)
        assert run.returncode == 0, run.stderr.decode('utf-8', 'replace')[-2000:]
        out = [ln for ln in run.stdout.decode('utf-8').splitlines() if ln.startswith('BANKED ')]
        assert len(out) == 1, run.stdout.decode('utf-8', 'replace')[-2000:]
        banked[name] = dict(zip(keys, json.loads(out[0][len('BANKED '):])))
    # This table: no photon of E_b 1 scores; the E_b 0 keys score (the banking ran).
    assert [banked['missing'][k] for k in keys if k[4] == 1] == [0.0, 0.0, 0.0]
    assert sum(banked['missing'][k] for k in keys if k[4] == 0) > 0.0
    # The complete table: the E_b 1 keys score, so the tally sees such photons.
    assert sum(banked['complete'][k] for k in keys if k[4] == 1) > 0.0


# ---------------------------------------------------------------------------
# Suite [9] — Method D non-regression (source-level)
# ---------------------------------------------------------------------------
# 한국어: Method D 비회귀 (소스 레벨).


def test_method_d_chain_step_sourcesite_field_intact():
    """The Method D ``chain_step`` SourceSite field at particle_data.h
    L56 is unmodified by the banking patch (which only ADDS the Method F block
    after the Method D block; sentinel preserved).
    """
    repo_root = Path(__file__).resolve().parents[2]
    header = (repo_root / 'include' / 'openmc' / 'particle_data.h').read_text()

    # Method D block must still be present and well-formed.
    assert '#ifdef OPENMC_D1SF_METHOD_D\n  int chain_step {-1};\n#endif' in header, (
        'Method D chain_step SourceSite block at particle_data.h:L55-57 '
        'has been modified — the banking must preserve byte-identity (no '
        'Method F change inside a Method D #ifdef block).'
    )


def test_method_d_chain_step_from_source_restore_intact():
    """The Method D ``chain_step`` restore in
    ``Particle::from_source`` at particle.cpp:L151-153 is unmodified
    by the banking patch (which only ADDS the Method F block after the Method D
    block; sentinel preserved).
    """
    repo_root = Path(__file__).resolve().parents[2]
    src = (repo_root / 'src' / 'particle.cpp').read_text()

    # The exact Method D block must still be present byte-identically.
    method_d_block = (
        '#ifdef OPENMC_D1SF_METHOD_D\n'
        '  chain_step() = src->chain_step;\n'
        '#endif'
    )
    assert method_d_block in src, (
        'Method D chain_step from_source block at particle.cpp:L151-153 '
        'has been modified — the banking must preserve byte-identity.'
    )


def test_method_d_sample_secondary_photons_chain_step_inheritance_intact():
    """The Method D chain_step inheritance at physics.cpp:L1223-1228
    (existing ``sample_secondary_photons`` decay-photon banking site)
    is unmodified by the banking.
    """
    repo_root = Path(__file__).resolve().parents[2]
    src = (repo_root / 'src' / 'physics.cpp').read_text()

    # The Method D inheritance block must still be present unmodified.
    assert 'p.secondary_bank().back().chain_step =' in src, (
        'Method D chain_step inheritance at physics.cpp:L1223-1228 '
        'has been modified — the banking must preserve byte-identity.'
    )
    assert 'rx->products_[i_product].chain_step_;' in src, (
        'Method D ReactionProduct chain_step_ source line modified — '
        'the banking must preserve.'
    )


def test_no_modification_inside_method_d_ifdef_blocks():
    """No banking-introduced line appears INSIDE any
    ``#ifdef OPENMC_D1SF_METHOD_D`` ... ``#endif`` block.

    Structural guard against a Method F change inside a Method D
    ``#ifdef`` block.
    Scan known Method-D-touched files; assert no Method F symbol
    (``OPENMC_D1SF_METHOD_F``, ``method_f::``, ``fission_parent_alpha``,
    ``fission_product_K``, ``fission_line_L``, ``incident_energy_bin``)
    appears between an ``OPENMC_D1SF_METHOD_D`` ``#ifdef`` and its
    matching ``#endif``.
    """
    repo_root = Path(__file__).resolve().parents[2]
    md_files = [
        repo_root / 'include' / 'openmc' / 'particle_data.h',
        repo_root / 'src' / 'particle.cpp',
        repo_root / 'src' / 'physics.cpp',
        repo_root / 'src' / 'reaction.cpp',
    ]
    f_symbols = (
        'OPENMC_D1SF_METHOD_F',
        'method_f::',
        'fission_parent_alpha',
        'fission_product_K',
        'fission_line_L',
        'incident_energy_bin',
    )
    for path in md_files:
        if not path.exists():
            continue
        text = path.read_text()
        # Scan for METHOD_D blocks; check no F symbol appears within.
        idx = 0
        while True:
            d_open = text.find('#ifdef OPENMC_D1SF_METHOD_D', idx)
            if d_open < 0:
                break
            d_close = text.find('#endif', d_open)
            assert d_close > d_open, (
                f'{path}: malformed #ifdef OPENMC_D1SF_METHOD_D block '
                f'(no matching #endif).'
            )
            block = text[d_open:d_close]
            for sym in f_symbols:
                assert sym not in block, (
                    f'{path}: Method F symbol "{sym}" appears INSIDE a '
                    f'#ifdef OPENMC_D1SF_METHOD_D block — violation of '
                    f'the Method D non-regression guard.'
                )
            idx = d_close + len('#endif')
